#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MTP drafts in the SGLang generator (SGLangEngine.Config.num_speculative_tokens = 3),
checked against the TorchTitan trainer scoring the same tokens.

Drafts change the decode kernels (SGLang's verify kernels), so tokens and logprobs are
not bitwise equal to the trainer's; each test bounds the gap instead.

  1. test_sampled_tokens_follow_the_trainer (temperature 1): the drafts are accepted,
     verify steps replay CUDA graphs, the sampled tokens follow the trainer's
     distribution, and their logprobs are close to the trainer's.
  2. test_greedy_tokens_are_the_trainers_argmax: every greedy token is the trainer's
     argmax, or within a near tie of it.
  3. test_cached_turn_resumes_the_drafts_state: test 2 on each session's next turn,
     which resumes the GDN state SGLang's verify commit snapshotted.
  4. test_same_seed_same_tokens: a seeded request samples the same tokens twice.
  5. test_drafts_at_the_context_limit: a request whose drafts reach past
     max_context_length stops at it.
  6. test_retracted_requests_resume: test 2 for requests that weight loads retract
     mid-decode, which come back on fresh ReplaySSM rings.
  7. test_weight_load_reaches_the_draft (runs last: it changes both models' weights):
     test 2 after a model state dict load, and the draft still shares the model's
     embedding and LM head.

Runs in the B200 RL CI job. Needs a Qwen3.5-0.8B checkpoint
(TORCHTITAN_QWEN3_5_0_8B_HF_PATH), whose mtp.* weights the drafts use, and the SGLang
environment (torchtitan/rl/generator/sglang/README.md):
    TORCHTITAN_QWEN3_5_0_8B_HF_PATH=<checkpoint> torchrun --nproc_per_node=1 -m pytest \
        tests/rl/unit_tests/gpu/test_sglang_mtp.py -v
"""

import dataclasses
import math
import os
import re
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import torch
import torch.distributed as dist

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.config import CommConfig, DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import utils as dist_utils
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import EngineRequest, FinishedRequest, SamplingConfig
from torchtitan.rl.rollout.types import Prompt
from torchtitan.tools.utils import activate_cuda_flash_attention_impl
from torchtitan_recipes.rl.alphabet_sort import rl_grpo_qwen3_5_9b_varlen
from torchtitan_recipes.rl.model_configs import build_rl_model_configs

from tests.rl.unit_tests.gpu.test_bitwise_parity import build_trainer_model
from tests.rl.unit_tests.gpu.test_sglang_bitwise_parity import load_trainer_weights

MODEL_ENV = "TORCHTITAN_QWEN3_5_0_8B_HF_PATH"
NUM_SPECULATIVE_TOKENS = 3


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
@unittest.skipUnless(MODEL_ENV in os.environ, f"set {MODEL_ENV}")
@unittest.skipUnless(
    dist.is_initialized() or "RANK" in os.environ, "requires torchrun launcher"
)
class TestSGLangMTP(unittest.TestCase):
    NUM_PROMPTS = 16
    PROMPT_LENGTH = 1024
    NEXT_TURN_SUFFIX_LENGTH = 8

    # Each bar leaves a margin over this test's numbers on one GB300. Measured 2.48
    # tokens per verify step. On a similar load, SGLang's default verify (argmax
    # drafts) gave 1.70 where this verify gave 2.37.
    MIN_TOKENS_PER_VERIFY_STEP = 2.0
    # Measured 0.014 at temperature 1; greedy 0.0021, and 0.0081 after the x1.01
    # weight load (0.0075 without drafts).
    MAX_MEAN_ABS_LOGPROB_DELTA_SAMPLED = 0.03
    MAX_MEAN_ABS_LOGPROB_DELTA_GREEDY = 0.01
    # The trainer's max logprob minus that of a greedy token. Measured at most 0.18
    # (0.14 without drafts): near ties that the trainer's and SGLang's kernels round
    # apart.
    MAX_GREEDY_ARGMAX_GAP = 0.25

    @classmethod
    def setUpClass(cls):
        from torchtitan.rl.generator.sglang.engine import SGLangEngine
        from transformers import AutoTokenizer

        checkpoint = os.environ[MODEL_ENV]
        activate_cuda_flash_attention_impl()
        if not dist.is_initialized():
            base_folder = tempfile.mkdtemp(prefix="rl_sglang_mtp_")
            cls.addClassCleanup(shutil.rmtree, base_folder, ignore_errors=True)
            dist_utils.init_distributed(CommConfig(), base_folder=base_folder)

        parallelism = ParallelismConfig(data_parallel_shard_degree=1)
        trainer_model, generator_model = build_rl_model_configs(
            build_model_config,
            "0.8B",
            trainer_parallelism=parallelism,
            generator_parallelism=InferenceParallelismConfig(),
            seq_len=4096,
        )
        config = rl_grpo_qwen3_5_9b_varlen()
        config = dataclasses.replace(
            config,
            hf_assets_path=checkpoint,
            trainer=dataclasses.replace(
                config.trainer, model=trainer_model, parallelism=parallelism
            ),
        )
        cls.precision = config.precision
        cls.max_context_length = generator_model.max_context_length
        cls.model, cls.device, cls.parallelism_context = build_trainer_model(config)

        cls.engine = SGLangEngine.Config(
            cuda_graph="breakable", num_speculative_tokens=NUM_SPECULATIVE_TOKENS
        ).build(
            model=generator_model,
            parallelism=InferenceParallelismConfig(),
            model_path=checkpoint,
            max_num_seqs=cls.NUM_PROMPTS,
            precision=config.precision,
            # Leave room for the trainer model in this process.
            gpu_memory_limit=0.5,
            max_num_batched_tokens=None,
            max_num_topk_logprobs=0,
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True, initial_load_path=checkpoint
            ),
            dist_moe_runtime=None,
            # Seeds the drafts' sampling and the verify coins, so the bars below give
            # the same verdict on every run.
            debug=DebugConfig(seed=0),
            # A model state dict load then clears SGLang's cache and retracts running
            # requests (tests 4, 6 and 7).
            reset_kv_cache_on_model_state_dict_load=True,
            model_state_dict_load_mode="gpu_fetch",
            vision_processor=None,
            mooncake_master_address=None,
            rank=dist.get_rank(),
            generator_name="generator",
            output_dir=tempfile.gettempdir(),
        )

        # Real text: drafts guess repeated or random text too easily or too badly.
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        rl_root = Path(__file__).resolve().parents[4] / "torchtitan" / "rl"
        text = "\n".join(path.read_text() for path in sorted(rl_root.rglob("*.md")))
        cls.token_ids = tokenizer.encode(text)
        if len(cls.token_ids) < cls.NUM_PROMPTS * cls.PROMPT_LENGTH:
            raise RuntimeError(
                f"{rl_root}'s markdown has only {len(cls.token_ids)} tokens"
            )
        cls.prompt_ids = [
            cls.token_ids[i * cls.PROMPT_LENGTH : (i + 1) * cls.PROMPT_LENGTH]
            for i in range(cls.NUM_PROMPTS)
        ]

    def _generate(
        self,
        prompt_ids: list[list[int]],
        *,
        temperature: float,
        max_tokens: int,
        load_at_steps: tuple[int, ...] = (),
    ) -> list[FinishedRequest]:
        """One completion per prompt, each with its own seed and session, in prompt
        order. Loads the trainer's weights before each step in ``load_at_steps``."""
        requests = []
        for i, ids in enumerate(prompt_ids):
            request = EngineRequest(
                request_id=f"{time.monotonic_ns()}-{i}",
                prompt=Prompt(token_ids=ids),
                sampling=SamplingConfig(
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=1000 + i,
                    stop_token_ids=[],
                ),
                group_id=i,
                routing_session_id=str(i),
                arrival_time=time.time(),
            )
            request.min_policy_version = 0
            requests.append(request)

        self.assertEqual(self.engine.add_requests(requests), [])
        finished = {}
        num_steps = 0
        while self.engine.has_unfinished_requests():
            if num_steps in load_at_steps:
                load_trainer_weights(self.engine, self.model, self.precision)
            for result in self.engine.step():
                finished[result.request_id] = result
            num_steps += 1
        self.assertGreater(num_steps, max(load_at_steps, default=-1))
        return [finished[request.request_id] for request in requests]

    def _trainer_scores(
        self, prompt_ids: list[int], result: FinishedRequest
    ) -> dict[str, torch.Tensor]:
        """The trainer's view of each completion token x: log p(x), the entropy of p,
        and max log p, for p the trainer's next-token distribution there."""
        sequence = torch.tensor(prompt_ids + result.token_ids, device=self.device)
        positions = torch.arange(len(sequence), device=self.device)
        with self.parallelism_context.activate_spmd(), torch.no_grad():
            logits = self.model(
                sequence,
                attention_metadata=self.model._get_attention_metadata(positions),
                positions=positions,
            )
        first = len(prompt_ids) - 1
        logprobs = torch.log_softmax(logits[first:-1].float(), dim=-1)
        token_logprobs = logprobs.gather(-1, sequence[first + 1 :, None])[:, 0]
        return {
            "token_logprobs": token_logprobs.cpu(),
            "entropy": -(logprobs.exp() * logprobs).sum(-1).cpu(),
            "max_logprobs": logprobs.max(-1).values.cpu(),
        }

    def _check_greedy(
        self, prompt_ids: list[list[int]], results: list[FinishedRequest]
    ) -> None:
        """Every greedy token is the trainer's argmax or within a near tie of it, and
        its logprob is close to the trainer's."""
        gaps, deltas = [], []
        for prompt, result in zip(prompt_ids, results, strict=True):
            scores = self._trainer_scores(prompt, result)
            gaps.append(scores["max_logprobs"] - scores["token_logprobs"])
            deltas.append(
                torch.tensor(result.token_logprobs) - scores["token_logprobs"]
            )
        gap, delta = torch.cat(gaps), torch.cat(deltas).abs()

        print(
            f"  greedy, {gap.numel()} tokens: argmax gap max {gap.max():.4f}, "
            f"logprob |delta| mean {delta.mean():.5f} max {delta.max():.4f}"
        )
        self.assertLessEqual(gap.max().item(), self.MAX_GREEDY_ARGMAX_GAP)
        self.assertLess(delta.mean().item(), self.MAX_MEAN_ABS_LOGPROB_DELTA_GREEDY)

    def test_sampled_tokens_follow_the_trainer(self):
        model_runner = self.engine._scheduler.tp_worker.model_runner
        graph_runner = model_runner.decode_cuda_graph_runner
        execute = graph_runner.execute
        num_verify_replays = 0

        def counting_execute(forward_batch, *args, **kwargs):
            nonlocal num_verify_replays
            num_verify_replays += forward_batch.forward_mode.is_target_verify()
            return execute(forward_batch, *args, **kwargs)

        graph_runner.execute = counting_execute
        try:
            results = self._generate(self.prompt_ids, temperature=1.0, max_tokens=512)
        finally:
            graph_runner.execute = execute
        self.assertGreater(num_verify_replays, 0)

        # The first token of each request comes from prefill.
        num_verify_tokens = sum(len(result.token_ids) - 1 for result in results)
        num_verify_steps = sum(
            result.metrics_inputs.num_verify_steps for result in results
        )
        tokens_per_verify_step = num_verify_tokens / num_verify_steps
        print(f"  tokens per verify step {tokens_per_verify_step:.2f}")
        self.assertGreater(tokens_per_verify_step, self.MIN_TOKENS_PER_VERIFY_STEP)

        # For x sampled from p, log p(x) + H(p) has mean 0. A sampler that favors
        # the draft's guesses (likelier tokens) raises it: greedy outputs score +0.25.
        statistics, deltas = [], []
        for prompt, result in zip(self.prompt_ids, results, strict=True):
            scores = self._trainer_scores(prompt, result)
            statistics.append(scores["token_logprobs"] + scores["entropy"])
            deltas.append(
                torch.tensor(result.token_logprobs) - scores["token_logprobs"]
            )
        statistic, delta = torch.cat(statistics), torch.cat(deltas).abs()

        standard_error = statistic.std().item() / math.sqrt(statistic.numel())
        print(
            f"  {statistic.numel()} tokens: log p + H mean {statistic.mean():+.4f} "
            f"(standard error {standard_error:.4f}); logprob |delta| mean "
            f"{delta.mean():.5f} max {delta.max():.4f}"
        )
        self.assertLess(abs(statistic.mean().item()), 3 * standard_error)
        self.assertLess(delta.mean().item(), self.MAX_MEAN_ABS_LOGPROB_DELTA_SAMPLED)
        # No token whose generator-to-trainer probability ratio leaves [0.2, 5].
        self.assertLess(delta.max().item(), math.log(5))

    def test_greedy_tokens_are_the_trainers_argmax(self):
        results = self._generate(self.prompt_ids, temperature=0.0, max_tokens=512)
        self._check_greedy(self.prompt_ids, results)

    def test_cached_turn_resumes_the_drafts_state(self):
        # Reversed: prompts no other test sends, so turn 1 caches them first.
        prompt_ids = [prompt[::-1] for prompt in self.prompt_ids[:8]]
        results = self._generate(prompt_ids, temperature=0.0, max_tokens=128)
        # Each next turn: the history, then a few tokens standing in for a tool result.
        next_prompt_ids = [
            prompt + result.token_ids + prompt[: self.NEXT_TURN_SUFFIX_LENGTH]
            for prompt, result in zip(prompt_ids, results, strict=True)
        ]
        next_results = self._generate(next_prompt_ids, temperature=0.0, max_tokens=128)
        for prompt, result in zip(prompt_ids, next_results, strict=True):
            # The cache covers the previous turn's completion too.
            self.assertGreater(result.metrics_inputs.num_cached_tokens, len(prompt))
        self._check_greedy(next_prompt_ids, next_results)

    def test_same_seed_same_tokens(self):
        runs = []
        for _ in range(2):
            # A load of the same weights clears SGLang's cache
            # (reset_kv_cache_on_model_state_dict_load), so both runs prefill alike.
            load_trainer_weights(self.engine, self.model, self.precision)
            runs.append(
                self._generate(self.prompt_ids[:4], temperature=1.0, max_tokens=128)
            )
        for first, second in zip(*runs, strict=True):
            self.assertEqual(first.token_ids, second.token_ids)

    def test_drafts_at_the_context_limit(self):
        # Prefill emits the token at max_context_length - 2; the verify step after it
        # runs drafts at max_context_length and max_context_length + 1. SGLang's context
        # and the engine's RoPE caches are CONTEXT_LENGTH_MARGIN tokens longer, and
        # tokens past the limit are cut.
        prompt = self.token_ids[-(self.max_context_length - 2) :]
        (result,) = self._generate([prompt], temperature=1.0, max_tokens=64)
        self.assertEqual(len(result.token_ids), 2)
        self.assertGreater(result.metrics_inputs.num_verify_steps, 0)

    def test_retracted_requests_resume(self):
        # RL loads weights while requests decode. Each load retracts the running
        # requests (reset_kv_cache_on_model_state_dict_load), which then prefill again
        # on new rows with empty ReplaySSM rings. Reversed: prompts no other test sends.
        prompt_ids = [prompt[::-1] for prompt in self.prompt_ids[8:16]]
        results = self._generate(
            prompt_ids, temperature=0.0, max_tokens=128, load_at_steps=(10, 22)
        )
        self.assertGreater(
            min(result.metrics_inputs.num_preemptions for result in results), 0
        )
        self._check_greedy(prompt_ids, results)

    def test_weight_load_reaches_the_draft(self):
        # Runs last (unittest orders tests by name): it changes both models' weights.
        with torch.no_grad():
            for param in self.model.parameters():
                param.mul_(1.01)
        load_trainer_weights(self.engine, self.model, self.precision)

        decoder = self.engine._get_model().model.decoder
        draft = self.engine._scheduler.draft_worker.draft_worker.draft_runner.model
        self.assertEqual(
            draft.model.embed_tokens.weight.data_ptr(),
            decoder.tok_embeddings.weight.data_ptr(),
        )
        self.assertEqual(
            draft.lm_head.weight.data_ptr(), decoder.lm_head.weight.data_ptr()
        )
        results = self._generate(self.prompt_ids[:8], temperature=0.0, max_tokens=128)
        self._check_greedy(self.prompt_ids[:8], results)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
@unittest.skipUnless(MODEL_ENV in os.environ, f"set {MODEL_ENV}")
@unittest.skipUnless(
    dist.is_initialized() or "RANK" in os.environ, "requires torchrun launcher"
)
class TestSGLangMTPSmallPool(unittest.TestCase):
    """The engine's admission rules with drafts, on a pool a few requests fill: the
    watermark (SGLangEngine.Config.watermark), the preemption switches, the capacity
    admission reads, and a GDN state cache that runs fewer requests than max_num_seqs.
    Also what the engine logs about a session's turns: its reusable history, and the
    prompt split of an abort. Builds only the engine.

    KV and GDN states share SGLang's unified pool, 58,920 tokens; a state takes 2,726 of
    them. A running request holds about 5 states, a finished session 2:

        3 requests of 3,000 tokens run    15 states + 9,000 KV tokens: 9,010 tokens free

    Each test starts from an empty cache, drives its own requests and leaves nothing
    running.
    """

    # Sets the pool to 58,920 tokens: its 20 state slots leave KV_TOKENS.
    MAX_TOTAL_TOKENS = 7132
    KV_TOKENS = 4400
    MAX_NUM_BATCHED_TOKENS = 2048
    MAX_NUM_SEQS = 8
    # SGLang sets aside 5 GDN state slots per running request, so it runs at most 4.
    NUM_STATE_SLOTS = 20
    MAX_TOKENS = 64

    @classmethod
    def setUpClass(cls):
        from torchtitan.rl.generator.sglang.engine import SGLangEngine
        from transformers import AutoTokenizer

        checkpoint = os.environ[MODEL_ENV]
        activate_cuda_flash_attention_impl()
        if not dist.is_initialized():
            base_folder = tempfile.mkdtemp(prefix="rl_sglang_mtp_small_pool_")
            cls.addClassCleanup(shutil.rmtree, base_folder, ignore_errors=True)
            dist_utils.init_distributed(CommConfig(), base_folder=base_folder)

        _, generator_model = build_rl_model_configs(
            build_model_config,
            "0.8B",
            trainer_parallelism=ParallelismConfig(data_parallel_shard_degree=1),
            generator_parallelism=InferenceParallelismConfig(),
            # Room for a 7,000-token prompt.
            seq_len=8192,
        )
        cls.engine = SGLangEngine.Config(
            cuda_graph="breakable",
            kv_cache_dtype="fp8",
            num_speculative_tokens=NUM_SPECULATIVE_TOKENS,
            extra_server_args={
                "max_total_tokens": cls.MAX_TOTAL_TOKENS,
                "max_mamba_cache_size": cls.NUM_STATE_SLOTS,
            },
        ).build(
            model=generator_model,
            parallelism=InferenceParallelismConfig(),
            model_path=checkpoint,
            max_num_seqs=cls.MAX_NUM_SEQS,
            precision=rl_grpo_qwen3_5_9b_varlen().precision,
            gpu_memory_limit=0.5,
            max_num_batched_tokens=cls.MAX_NUM_BATCHED_TOKENS,
            max_num_topk_logprobs=0,
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True, initial_load_path=checkpoint
            ),
            dist_moe_runtime=None,
            debug=DebugConfig(seed=0),
            reset_kv_cache_on_model_state_dict_load=False,
            model_state_dict_load_mode="gpu_fetch",
            vision_processor=None,
            mooncake_master_address=None,
            rank=dist.get_rank(),
            generator_name="generator",
            output_dir=tempfile.gettempdir(),
        )
        cls.scheduler = cls.engine._scheduler
        allocator = cls.scheduler.token_to_kv_pool_allocator
        cls.pool_tokens = allocator.size
        cls.state_tokens = allocator.admission_rules().state_slot_cost
        cls.watermark_tokens = int(0.1 * cls.pool_tokens)

        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        rl_root = Path(__file__).resolve().parents[4] / "torchtitan" / "rl"
        text = "\n".join(path.read_text() for path in sorted(rl_root.rglob("*.md")))
        cls.token_ids = tokenizer.encode(text)

    def setUp(self):
        # The tests' numbers count from an empty cache.
        self.assertTrue(self.scheduler.flush_cache(empty_cache=False))
        type(self).next_token = 0

    def _prompt(self, num_tokens: int) -> list[int]:
        """Text no request sent since the cache was emptied, so no prefix is cached."""
        start = self.next_token
        type(self).next_token += num_tokens
        prompt = self.token_ids[start : start + num_tokens]
        self.assertEqual(len(prompt), num_tokens)
        return prompt

    def _free_tokens(self) -> int:
        """What SGLang's prefill admission counts as free: unused tokens, and cached KV it
        can evict (cached GDN states it can evict do not count)."""
        allocator = self.scheduler.token_to_kv_pool_allocator
        return (
            allocator.available_size() + self.scheduler.tree_cache.full_evictable_size()
        )

    def _admission_tokens(self, num_prompt_tokens: int) -> int:
        """What SGLang's prefill admission sets aside for a new turn: its prompt, its
        reply, a page and one state slot (its other state slots come later)."""
        return num_prompt_tokens + self.MAX_TOKENS + 1 + self.state_tokens

    def _run_first_turns(self, session_ids: list[str], num_prompt_tokens: int) -> None:
        """Run one turn of each new session, at most max_num_seqs at a time, and keep the
        sessions, so their KV and GDN states stay cached."""
        finished: dict[str, FinishedRequest] = {}
        for start in range(0, len(session_ids), self.MAX_NUM_SEQS):
            requests = [
                self._request(session_id, num_prompt_tokens, group_id=1)
                for session_id in session_ids[start : start + self.MAX_NUM_SEQS]
            ]
            self.assertEqual(self.engine.add_requests(requests), [])
            while self.engine.has_unfinished_requests():
                self._step(finished)

    def _request(
        self, request_id: str, num_prompt_tokens: int, *, group_id: int
    ) -> EngineRequest:
        request = EngineRequest(
            request_id=request_id,
            prompt=Prompt(token_ids=self._prompt(num_prompt_tokens)),
            sampling=SamplingConfig(
                temperature=1.0, max_tokens=self.MAX_TOKENS, seed=1, stop_token_ids=[]
            ),
            group_id=group_id,
            routing_session_id=request_id,
            arrival_time=time.time(),
        )
        request.min_policy_version = 0
        return request

    def _waiting(self) -> set[str]:
        return {req.rid for req in self.scheduler.waiting_queue}

    def _running(self) -> set[str]:
        return {req.rid for req in self.scheduler.running_batch.reqs}

    def _step(self, finished: dict[str, FinishedRequest]) -> None:
        for result in self.engine.step():
            finished[result.request_id] = result

    def _turn_while_requests_run(
        self,
        *,
        num_running: int,
        num_running_prompt_tokens: int,
        running_group_id: int,
        num_turn_prompt_tokens: int,
        turn_group_id: int,
    ):
        """Start `num_running` requests, then a new turn once they all run; return each
        request's result, the steps at which the turn left SGLang's waiting queue and the
        first running request finished, and the free tokens (`_free_tokens`) the turn
        found."""
        finished: dict[str, FinishedRequest] = {}
        running_ids = [f"running{i}" for i in range(num_running)]
        requests = [
            self._request(
                request_id, num_running_prompt_tokens, group_id=running_group_id
            )
            for request_id in running_ids
        ]
        self.assertEqual(self.engine.add_requests(requests), [])
        while self._running() != set(running_ids):
            self._step(finished)
            # A request that ends before the others run would keep this loop waiting.
            self.assertEqual(finished, {})
        free_tokens = self._free_tokens()

        turn = self._request("turn", num_turn_prompt_tokens, group_id=turn_group_id)
        self.assertEqual(self.engine.add_requests([turn]), [])
        step, turn_admitted_at, first_finish_at = 0, None, None
        while self.engine.has_unfinished_requests():
            self._step(finished)
            step += 1
            if first_finish_at is None and set(finished) & set(running_ids):
                first_finish_at = step
            if turn_admitted_at is None and "turn" not in self._waiting():
                turn_admitted_at = step
        self.engine.release_sessions([*running_ids, "turn"], [])
        print(
            f"  {free_tokens} tokens free, turn admitted at step {turn_admitted_at}, "
            f"first finish {first_finish_at}"
        )
        return finished, turn_admitted_at, first_finish_at, free_tokens

    def test_kv_cache_capacity_leaves_out_the_watermark_and_a_chunk(self):
        # The other tests' numbers assume this pool.
        self.assertEqual(
            self.pool_tokens - self.NUM_STATE_SLOTS * self.state_tokens, self.KV_TOKENS
        )
        capacity = self.engine.kv_cache_capacity()
        self.assertEqual(
            capacity.num_blocks,
            self.pool_tokens - self.watermark_tokens - self.MAX_NUM_BATCHED_TOKENS,
        )
        self.assertEqual(capacity.blocks_per_state, self.state_tokens)

    def test_a_turn_over_the_watermark_waits_for_a_running_request_to_leave(self):
        # 3 running requests of 3,000 tokens leave about 9,010 tokens free. The turn fits
        # that room but leaves less than the watermark (5,892) free:
        #   the turn   500 prompt + 64 reply + 1 + a state slot (2,726) = 3,291
        #              > 9,010 - 5,892 = 3,118
        (
            finished,
            turn_admitted_at,
            first_finish_at,
            free_tokens,
        ) = self._turn_while_requests_run(
            num_running=3,
            num_running_prompt_tokens=3000,
            running_group_id=1,
            num_turn_prompt_tokens=500,
            turn_group_id=1,
        )
        turn_tokens = self._admission_tokens(500)
        self.assertLess(free_tokens - self.watermark_tokens, turn_tokens)
        self.assertLessEqual(turn_tokens, free_tokens - 3 * self.MAX_TOKENS)
        self.assertGreaterEqual(turn_admitted_at, first_finish_at)
        # Admitted within a few steps of the room coming back.
        self.assertLessEqual(turn_admitted_at, first_finish_at + 3)
        self.assertEqual(len(finished["turn"].token_ids), self.MAX_TOKENS)

    def test_an_older_groups_turn_retracts_no_running_request(self):
        # The 4 running requests fill SGLang's running cap. Group 1 is 49 ids older than
        # group 50: SGLang's default preemption would retract a running request for it.
        # Only a request that leaves makes room.
        num_running = self.scheduler.max_running_requests
        finished, turn_admitted_at, first_finish_at, _ = self._turn_while_requests_run(
            num_running=num_running,
            num_running_prompt_tokens=700,
            running_group_id=50,
            num_turn_prompt_tokens=100,
            turn_group_id=1,
        )
        self.assertGreaterEqual(turn_admitted_at, first_finish_at)
        self.assertEqual(
            [result.metrics_inputs.num_preemptions for result in finished.values()],
            [0] * (num_running + 1),
        )

    def test_requests_above_sglangs_running_cap_wait_in_its_queue(self):
        # The build asked for 8 running requests and SGLang keeps 4: the engine warns.
        num_kept = self.scheduler.max_running_requests
        self.assertEqual(num_kept, self.NUM_STATE_SLOTS // 5)
        with self.assertLogs(type(self.engine).__module__, level="WARNING") as logs:
            self.engine._check_speculative_state_pool(self.MAX_NUM_SEQS)
        self.assertIn(
            f"SGLang runs at most {num_kept} requests at once, fewer than "
            f"max_num_seqs={self.MAX_NUM_SEQS}",
            logs.output[0],
        )

        # All 8 finish: 4 run at once, the others wait in SGLang's queue.
        request_ids = [f"request{i}" for i in range(self.MAX_NUM_SEQS)]
        requests = [
            self._request(request_id, 200, group_id=1) for request_id in request_ids
        ]
        self.assertEqual(self.engine.add_requests(requests), [])
        finished: dict[str, FinishedRequest] = {}
        max_running, max_waiting = 0, 0
        while self.engine.has_unfinished_requests():
            self._step(finished)
            max_running = max(max_running, len(self._running()))
            max_waiting = max(max_waiting, len(self._waiting()))
        self.engine.release_sessions(request_ids, [])
        print(f"  at most {max_running} running, {max_waiting} waiting")

        self.assertEqual(max_running, num_kept)
        self.assertGreater(max_waiting, 0)
        self.assertEqual(
            [len(finished[request_id].token_ids) for request_id in request_ids],
            [self.MAX_TOKENS] * self.MAX_NUM_SEQS,
        )

    def test_nothing_running_admits_a_turn_over_the_watermark(self):
        # 8 idle sessions, run one at a time, keep 16 state slots: about 15,300 tokens count
        # as free. A 7,000-token turn takes 9,791 and leaves about 5,500, under the 5,892
        # watermark.
        # TODO: with 9 idle sessions (18 of the 20 state slots) the turn fits but never
        #   starts; cause not found yet.
        idle_ids = [f"idle{i}" for i in range(8)]
        for idle_id in idle_ids:
            self._run_first_turns([idle_id], 200)
        free_tokens = self._free_tokens()
        turn_tokens = self._admission_tokens(7000)
        self.assertLess(free_tokens - turn_tokens, self.watermark_tokens)
        self.assertGreaterEqual(free_tokens, turn_tokens)

        finished: dict[str, FinishedRequest] = {}
        self.assertEqual(
            self.engine.add_requests([self._request("alone", 7000, group_id=1)]), []
        )
        self._step(finished)
        self.assertNotIn("alone", self._waiting())
        while self.engine.has_unfinished_requests():
            self._step(finished)
        self.assertEqual(len(finished["alone"].token_ids), self.MAX_TOKENS)
        self.engine.release_sessions([*idle_ids, "alone"], [])

    def test_idle_sessions_do_not_hold_back_a_turn(self):
        # Six finished turns stay cached for their sessions: their states and about
        # 21,400 KV tokens.
        idle_ids = [f"idle{i}" for i in range(6)]
        self._run_first_turns(idle_ids, 3500)

        # One request runs; a new turn needs room only the idle sessions' KV can give.
        finished: dict[str, FinishedRequest] = {}
        self.assertEqual(
            self.engine.add_requests([self._request("runs", 200, group_id=1)]), []
        )
        while "runs" not in self._running():
            self._step(finished)
        unused_tokens = self.scheduler.token_to_kv_pool_allocator.available_size()
        turn_tokens = self._admission_tokens(600)
        self.assertLess(unused_tokens - self.watermark_tokens, turn_tokens)
        self.assertLessEqual(
            turn_tokens,
            self._free_tokens() - self.MAX_TOKENS - self.watermark_tokens,
        )
        self.assertEqual(
            self.engine.add_requests([self._request("turn", 600, group_id=1)]), []
        )
        for _ in range(2):
            self._step(finished)
        self.assertNotIn("turn", self._waiting())
        self.assertNotIn("runs", finished)

        while self.engine.has_unfinished_requests():
            self._step(finished)
        self.engine.release_sessions([*idle_ids, "runs", "turn"], [])

    def test_a_turn_after_an_eviction_reports_its_computed_reusable_history(self):
        """Three sessions of one turn, 1,000 prompt + 64 reply tokens, then their next turns:

        kept      next turn at once                         1,024 reusable, 0 computed
        changed   ... with the reply's last token changed   1,024 reusable, 0 computed
        evicted   8 new sessions evict its state first      1,024 reusable, all computed
        """
        finished: dict[str, FinishedRequest] = {}

        def run(request: EngineRequest) -> FinishedRequest:
            self.assertEqual(self.engine.add_requests([request]), [])
            while self.engine.has_unfinished_requests():
                self._step(finished)
            return finished[request.request_id]

        def next_turn(session_id: str, request: EngineRequest, reply: FinishedRequest):
            next_request = self._request(f"{session_id}/1", 100, group_id=1)
            reply_token_ids = reply.token_ids
            if session_id == "changed":
                # As a renderer that writes its own stop token after a reply cut by length.
                reply_token_ids = reply_token_ids[:-1] + [reply_token_ids[-1] + 1]
            next_request.prompt = Prompt(
                token_ids=request.prompt.token_ids
                + reply_token_ids
                + next_request.prompt.token_ids
            )
            next_request.routing_session_id = session_id
            return run(next_request)

        def logged_counts() -> str:
            with self.assertLogs(type(self.engine).__module__, level="INFO") as logs:
                self.engine.log_stats(step=1)
            return logs.output[-1]

        logged_counts()
        for session_id in ("kept", "changed", "evicted"):
            request = self._request(f"{session_id}/0", 1000, group_id=1)
            request.routing_session_id = session_id
            reply = run(request)
            self.assertEqual(len(reply.token_ids), self.MAX_TOKENS)
            if session_id == "evicted":
                # 8 new sessions need more state slots than the pool has left: SGLang
                # evicts the oldest cached states, this session's among them.
                filler_ids = [f"filler{i}" for i in range(self.MAX_NUM_SEQS)]
                self._run_first_turns(filler_ids, 200)
                self.engine.release_sessions(filler_ids, [])
            logged_counts()
            turn = next_turn(session_id, request, reply)
            line = logged_counts()
            cached = turn.metrics_inputs.num_cached_tokens
            print(f"  {session_id}: {cached} cached; {line}")
            self.assertIn("reusable history: 1024 tokens", line)
            if session_id in ("kept", "changed"):
                self.assertGreaterEqual(cached, 1024)
                self.assertIn("0.00% computed", line)
            else:
                self.assertLess(cached, 1024)
                self.assertIn(f"{100 * (1024 - cached) / 1024:.2f}% computed", line)
        self.engine.release_sessions(["kept", "changed", "evicted"], [])

    def test_a_non_finite_abort_logs_its_prompt_split(self):
        # The session's second turn reads its first from the cache, then its first token
        # increment turns NaN.
        finished: dict[str, FinishedRequest] = {}
        request = self._request("poisoned/0", 1000, group_id=1)
        request.routing_session_id = "poisoned"
        self.assertEqual(self.engine.add_requests([request]), [])
        while self.engine.has_unfinished_requests():
            self._step(finished)

        turn = self._request("poisoned/1", 100, group_id=1)
        turn.prompt = Prompt(
            token_ids=request.prompt.token_ids
            + finished[request.request_id].token_ids
            + turn.prompt.token_ids
        )
        turn.routing_session_id = "poisoned"
        collector = self.engine._output_collector
        receive_tokens = collector._receive_tokens

        def poisoning_receive_tokens(output):
            for i, request_id in enumerate(output.rids):
                if request_id == turn.request_id:
                    increment = list(output.output_token_logprobs_val[i])
                    increment[-1] = float("nan")
                    output.output_token_logprobs_val[i] = increment
            receive_tokens(output)

        collector._receive_tokens = poisoning_receive_tokens
        try:
            with self.assertLogs(type(self.engine).__module__, level="WARNING") as logs:
                self.assertEqual(self.engine.add_requests([turn]), [])
                while self.engine.has_unfinished_requests():
                    self._step(finished)
        finally:
            collector._receive_tokens = receive_tokens
        self.engine.release_sessions(["poisoned"], [])
        line = next(output for output in logs.output if "Prompt tokens" in output)
        print(f"  {line}")

        self.assertEqual(finished[turn.request_id].finish_reason, "abort")
        num_prompt_tokens = len(turn.prompt.token_ids)
        match = re.search(
            r"Prompt tokens: device-cached (\d+), host-loaded 0, computed (\d+)",
            line,
        )
        num_cached, num_computed = int(match[1]), int(match[2])
        self.assertGreaterEqual(num_cached, 1024)
        self.assertEqual(num_cached + num_computed, num_prompt_tokens)
