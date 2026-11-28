#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Test bitwise parity between the SGLang generator and the TorchTitan trainer.

  1. test_trainer_vs_sglang_decode:
      SGLang decode logprobs == trainer prefill logprobs of [prompt + completion]
      at the completion's positions, for completions sampled at temperature 1.
  2. test_sglang_decode_batch_invariance:
      A seeded request decodes the same tokens with the same logprobs alone and in
      a batch of mixed-length requests, after its prompt is cached.
  3. test_trainer_vs_sglang_decode_after_cached_turn:
      Test 1 for each session's next turn (its prompt extends the previous turn's
      prompt and completion), which resumes the session's cached prefix: KV, and
      the recurrent state of GDN and KDA layers.
  4. test_trainer_vs_sglang_decode_after_model_state_dict_load:
      Test 1 after perturbed trainer weights are loaded into SGLang in place (CUDA
      graphs kept) and requests move to the next policy version's cache salt.
  5. test_sglang_decode_across_model_state_dict_load:
      Loading the same weights while requests decode leaves their tokens and
      logprobs unchanged.
  6. test_prefill_replays_cuda_graphs:
      With prefill CUDA graphs ("breakable" or "full"), a prefill of new prompts
      replays one, rather than falling back to eager, and the finished requests
      carry the padded and unpadded forward token counts.
  7. test_context_length_limits (TestSGLangBitwiseParityVarlen only):
      As in vLLM, a prompt of max_context_length - 1 tokens runs and stops at
      max_context_length tokens in total, and a prompt of max_context_length
      tokens is rejected.
  8. test_aborts_request_with_non_finite_logprob (TestSGLangBitwiseParityVarlen only):
      A running request whose logprobs turn NaN, or the clamped -inf, is aborted
      early and returns no tokens; the other request of its batch finishes.
  9. test_a_session_retries_a_non_finite_turn_without_its_cached_kv
      (TestSGLangBitwiseParityVarlen only): after a non-finite abort, the session's retry
      reads no cached KV, and a sibling of the same prompt keeps reading it.
  10. test_a_request_without_a_session_opens_none (TestSGLangBitwiseParityVarlen only):
      A request without a session id (a late request of a released group) opens
      no SGLang session.

Debug models with random weights start from the trainer's weights, loaded through the
same in-place model state dict load.

TestSGLangFp8KVCacheGDNHiCache runs the GDN HiCache tests with an fp8 KV cache at TP 1
(one process), outside batch-invariant mode: tests 1, 3 and 4 and
test_trainer_vs_sglang_decode_after_host_load_back compare logprobs within a tolerance.

Runs in the B200 RL CI job.
Run each class in its own launch, with as many processes as its DP x TP degree (one
for TestSGLangBitwiseParityKDA, four for TestSGLangBitwiseParityMoEDPEP,
TestSGLangBitwiseParityKDADPEP and TestSGLangBitwiseParityDistMoEDPEP, else two),
with the SGLang environment (see
torchtitan/rl/generator/sglang/README.md; the Dist-MoE classes also need the dist_moe
package):
    torchrun --nproc_per_node=2 -m pytest \
        tests/rl/unit_tests/gpu/test_sglang_bitwise_parity.py::TestSGLangBitwiseParityVarlen -v
"""

import dataclasses
import functools
import importlib.util
import os
import shutil
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import distribute_tensor, DTensor

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import compute_logprobs, compute_topk_logprobs
from torchtitan.config import CommConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.batch_invariant import set_batch_invariance
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.models.deepseek_v3 import (
    build_model_config as build_deepseek_v3_model_config,
)
from torchtitan.models.kimi_k3 import build_model_config as build_kimi_k3_model_config
from torchtitan.models.muse_glimmer import (
    build_model_config as build_muse_glimmer_model_config,
)
from torchtitan.models.qwen3_5 import build_model_config as build_qwen3_5_model_config
from torchtitan.rl.controller.controller import Controller
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import EngineRequest, FinishedRequest, SamplingConfig
from torchtitan.rl.rollout.types import Prompt
from torchtitan.tools.utils import activate_cuda_flash_attention_impl
from torchtitan_recipes.rl.alphabet_sort import (
    rl_grpo_qwen3_0_6b_varlen_batch_invariant,
    rl_grpo_qwen3_5_9b_varlen,
)
from torchtitan_recipes.rl.model_configs import build_rl_model_configs
from torchtitan_recipes.tests.rl.alphabet_sort import (
    rl_grpo_kimi_k3_debug_varlen_batch_invariant,
    rl_grpo_qwen3_5_debug_varlen,
    rl_grpo_qwen3_moe_debug_varlen_batch_invariant,
)

from tests.rl.unit_tests.gpu.test_bitwise_parity import (
    build_trainer_model,
    compute_trainer_prefill_logprobs,
    kimi_k3_debug_bitwise_config,
    make_prompt_tokens,
    qwen3_5_debug_bitwise_config,
)

# Each class runs under its own torchrun launch (see the module docstring).
pytestmark = pytest.mark.multi_gpu


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
@unittest.skipUnless(
    dist.is_initialized() or "RANK" in os.environ,
    "requires torchrun launcher",
)
class SGLangBitwiseParityTestBase(unittest.TestCase):
    __test__ = False
    config_fn = None
    # Load the trainer's weights into the generator before the tests, for debug
    # models whose random weights each side would initialize differently.
    sync_weights_from_trainer = False
    # CUDA graphs SGLang captures (SGLangEngine.Config.cuda_graph).
    cuda_graph = "full"
    # SGLangEngine.Config.extra_server_args.
    extra_server_args = {}
    # SGLangEngine.Config.kv_cache_dtype.
    kv_cache_dtype = "auto"
    # SGLangEngine.Config.num_speculative_tokens: MTP drafts per decode step.
    num_speculative_tokens = 0
    BATCH_SIZE = 5
    PROMPT_LENGTH = 150
    MAX_GEN_TOKENS = 50
    # Tokens a cached turn's prompt adds after the previous turn's completion. Even,
    # which keeps that turn's packed batch even: the trainer's MoE at EP 2 splits it
    # evenly over TP 2.
    NEXT_TURN_SUFFIX_LENGTH = 8
    # The policy version of the engine's weights, which salts the requests' KV.
    policy_version = 0
    # Off by default, so test 4 covers the cache salt.
    reset_kv_cache_on_model_state_dict_load = False
    # SGLang's chunked prefill budget (Engine max_num_batched_tokens); None: its default.
    max_num_batched_tokens = None
    # Top-k logprobs per generated token, as score centering requests them.
    NUM_TOPK_LOGPROBS = 4

    @classmethod
    def setUpClass(cls):
        from torchtitan.rl.generator.sglang.engine import SGLangEngine
        from transformers import AutoTokenizer

        config = cls.config_fn()
        hf_path = os.environ.get("HF_ASSETS_PATH")
        if hf_path:
            config.hf_assets_path = hf_path
        activate_cuda_flash_attention_impl()
        # Enable batch-invariant mode BEFORE init_distributed
        set_batch_invariance(config.trainer.debug.batch_invariant)
        if not dist.is_initialized():
            base_folder = tempfile.mkdtemp(prefix="rl_sglang_bitwise_")
            cls.addClassCleanup(shutil.rmtree, base_folder, ignore_errors=True)
            dist_utils.init_distributed(CommConfig(), base_folder=base_folder)

        cls.precision = config.precision
        cls.max_context_length = config.generator.model.max_context_length
        cls.model, cls.device, cls.parallelism_context = build_trainer_model(config)
        # Same workaround as test_bitwise_parity: the trainer and the generator
        # build equal but separate meshes in this process.
        torch._C._clear_DTensor_sharding_propagator_cache()
        DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding.cache_clear()

        cls.engine = SGLangEngine.Config(
            cuda_graph=cls.cuda_graph,
            extra_server_args=cls.extra_server_args,
            kv_cache_dtype=cls.kv_cache_dtype,
            num_speculative_tokens=cls.num_speculative_tokens,
        ).build(
            model=config.generator.model,
            parallelism=config.generator.parallelism,
            model_path=config.hf_assets_path,
            max_num_seqs=cls.BATCH_SIZE,
            precision=config.precision,
            # Leave room for the trainer model in this process.
            gpu_memory_limit=0.5,
            max_num_batched_tokens=cls.max_num_batched_tokens,
            max_num_topk_logprobs=cls.NUM_TOPK_LOGPROBS,
            checkpointer=(
                None
                if cls.sync_weights_from_trainer
                else CheckpointManager.Config(
                    initial_load_in_hf=True,
                    initial_load_path=config.hf_assets_path,
                )
            ),
            dist_moe_runtime=config.generator.dist_moe_runtime,
            # SGLang samples with the requests' seeds only with DebugConfig.seed.
            debug=dataclasses.replace(config.generator.debug, seed=0),
            reset_kv_cache_on_model_state_dict_load=(
                cls.reset_kv_cache_on_model_state_dict_load
            ),
            model_state_dict_load_mode="gpu_fetch",
            vision_processor=None,
            mooncake_master_address=None,
            rank=dist.get_rank(),
            generator_name="generator",
            output_dir=tempfile.gettempdir(),
        )
        if cls.sync_weights_from_trainer:
            load_trainer_weights(cls.engine, cls.model, cls.precision)
        tokenizer = AutoTokenizer.from_pretrained(config.hf_assets_path)
        cls.prompt_ids = make_prompt_tokens(
            cls.BATCH_SIZE, cls.PROMPT_LENGTH, tokenizer
        )

    @classmethod
    def tearDownClass(cls):
        if dist.is_initialized():
            dist.barrier()

    def _generate(
        self,
        prompt_ids: list[list[int]],
        *,
        load_at_step: int = -1,
        num_topk_logprobs: int = 0,
    ) -> list[FinishedRequest]:
        """Sample a completion of each prompt at temperature 1, each with its own seed
        and session, and return the results in prompt order. Equal prompts form one
        rollout group.

        With ``load_at_step`` >= 0, load the trainer's weights before that step.
        """
        requests = []
        for i, ids in enumerate(prompt_ids):
            request = EngineRequest(
                request_id=f"{time.monotonic_ns()}-{i}",
                prompt=Prompt(token_ids=ids),
                sampling=SamplingConfig(
                    temperature=1.0,
                    max_tokens=self.MAX_GEN_TOKENS,
                    seed=1000 + i,
                    stop_token_ids=[],
                    num_topk_logprobs=num_topk_logprobs,
                ),
                group_id=prompt_ids.index(ids),
                routing_session_id=str(i),
                arrival_time=time.time(),
            )
            request.min_policy_version = self.policy_version
            requests.append(request)
        self.assertEqual(self.engine.add_requests(requests), [])
        finished = {}
        num_steps = 0
        while self.engine.has_unfinished_requests():
            if num_steps == load_at_step:
                load_trainer_weights(self.engine, self.model, self.precision)
            for result in self.engine.step():
                finished[result.request_id] = result
            num_steps += 1
        self.assertGreater(num_steps, load_at_step)
        return [finished[request.request_id] for request in requests]

    def _assert_bitwise_equal(self, name, a, b) -> None:
        a = torch.as_tensor(a, dtype=torch.float32).cpu()
        b = torch.as_tensor(b, dtype=torch.float32).cpu()
        self.assertEqual(a.shape, b.shape, name)
        max_delta = (a - b).abs().max().item() if a.numel() else 0.0
        print(f"  {name}: max_delta={max_delta:.2e}, equal={torch.equal(a, b)}")
        self.assertTrue(
            torch.equal(a, b), f"{name}: NOT bitwise identical ({max_delta=:.2e})"
        )

    def _before_trainer_forward(self, sequences: list[list[int]]) -> None:
        """Hook run before each trainer forward of ``sequences``."""

    def _assert_trainer_logprobs_match(self, name, trainer_logprobs, sglang_logprobs):
        """SGLang's logprobs of its sampled tokens equal the trainer's, bitwise."""
        self._assert_bitwise_equal(name, trainer_logprobs, sglang_logprobs)

    def _trainer_logprobs(self, token_ids):
        """``compute_trainer_prefill_logprobs`` of the trainer model."""
        self._before_trainer_forward(
            token_ids if isinstance(token_ids[0], list) else [token_ids]
        )
        with self.parallelism_context.activate_spmd(), torch.no_grad():
            return compute_trainer_prefill_logprobs(self.model, token_ids, self.device)

    def _check_trainer_vs_sglang_decode(
        self, prompt_ids: list[list[int]]
    ) -> list[FinishedRequest]:
        """Generate from ``prompt_ids`` and check the completions' logprobs against the
        trainer's prefill of prompt and completion; return the results."""
        results = self._generate(prompt_ids)
        sequences = [
            prompt + result.token_ids
            for prompt, result in zip(prompt_ids, results, strict=True)
        ]
        trainer_lps = self._trainer_logprobs(sequences)
        if dist.get_rank() == 0:
            for i, (prompt, result) in enumerate(zip(prompt_ids, results)):
                self._assert_trainer_logprobs_match(
                    f"seq {i}: trainer prefill vs SGLang decode",
                    trainer_lps[i][len(prompt) - 1 :],
                    result.token_logprobs,
                )
        return results

    def test_trainer_vs_sglang_decode(self):
        # The last two requests share a prompt that no earlier test cached, like two
        # samples of a rollout group: the second must reuse the first's prompt KV.
        shared_prompt = self.prompt_ids[0][::-1]
        prompt_ids = self.prompt_ids[:-2] + [shared_prompt, shared_prompt]
        results = self._check_trainer_vs_sglang_decode(prompt_ids)
        if dist.get_rank() == 0:
            self.assertGreater(results[-1].metrics_inputs.num_cached_tokens, 0)

    def test_trainer_vs_sglang_topk_logprobs(self):
        """Score centering's top-k logprobs: SGLang's at decode equal the trainer's
        ``compute_topk_logprobs`` at the same ids, so its coefficients are 0."""
        results = self._generate(
            self.prompt_ids, num_topk_logprobs=self.NUM_TOPK_LOGPROBS
        )
        sequences = [
            prompt + result.token_ids
            for prompt, result in zip(self.prompt_ids, results, strict=True)
        ]
        trainer_topk = self._trainer_topk_logprobs(
            sequences,
            prompt_lengths=[len(prompt) for prompt in self.prompt_ids],
            topk_token_ids=[result.topk_token_ids for result in results],
        )
        if dist.get_rank() == 0:
            for i, (result, expected) in enumerate(zip(results, trainer_topk)):
                self.assertEqual(
                    result.topk_token_ids.shape,
                    (len(result.token_ids), self.NUM_TOPK_LOGPROBS),
                )
                self._assert_bitwise_equal(
                    f"seq {i}: trainer prefill vs SGLang decode top-k",
                    expected,
                    result.topk_logprobs,
                )

    def _trainer_topk_logprobs(self, sequences, *, prompt_lengths, topk_token_ids):
        """The trainer's ``compute_topk_logprobs`` of ``topk_token_ids`` at each
        completion position, from one packed prefill of ``sequences``."""
        self._before_trainer_forward(sequences)
        with self.parallelism_context.activate_spmd(), torch.no_grad():
            packed = torch.cat(
                [torch.tensor(ids, device=self.device) for ids in sequences]
            )
            positions = torch.cat(
                [torch.arange(len(ids), device=self.device) for ids in sequences]
            )
            logits = self.model(
                packed,
                attention_metadata=self.model._get_attention_metadata(positions),
                positions=positions,
            )
            # Position p predicts token p + 1: a completion's rows start at prompt - 1.
            packed_token_ids = torch.zeros(
                packed.shape[0], self.NUM_TOPK_LOGPROBS, dtype=torch.int64
            )
            starts = []
            offset = 0
            for ids, prompt_length, rows in zip(
                sequences, prompt_lengths, topk_token_ids, strict=True
            ):
                start = offset + prompt_length - 1
                packed_token_ids[start : start + len(rows)] = torch.from_numpy(rows)
                starts.append((start, len(rows)))
                offset += len(ids)
            # Each position's next token (0 past a sequence's end, never read).
            labels = torch.cat(
                [torch.tensor(ids[1:] + [0], device=self.device) for ids in sequences]
            )
            tp_group = spmd_mesh_group("tp")
            vocab_size = self.model.config.lm_head.out_features
            temperature = torch.ones(packed.shape[0], device=self.device)
            logprobs = compute_topk_logprobs(
                logits,
                packed_token_ids.to(self.device),
                labels=labels,
                label_logprobs=compute_logprobs(
                    logits,
                    labels,
                    vocab_parallel_group=tp_group,
                    global_vocab_size=vocab_size,
                    temperature=temperature,
                ),
                vocab_parallel_group=tp_group,
                global_vocab_size=vocab_size,
                temperature=temperature,
            )
            return [logprobs[start : start + length] for start, length in starts]

    def test_sglang_decode_batch_invariance(self):
        (single,) = self._generate(self.prompt_ids[:1])
        batched = self._generate(self.prompt_ids)[0]
        if dist.get_rank() == 0:
            self.assertEqual(single.token_ids, batched.token_ids)
            self._assert_bitwise_equal(
                "seq 0: SGLang decode(bsz=1) vs decode(bsz=5)",
                single.token_logprobs,
                batched.token_logprobs,
            )

    def test_trainer_vs_sglang_decode_after_cached_turn(self):
        results = self._generate(self.prompt_ids)
        # Each next turn: the history, then a few tokens standing in for a tool result.
        next_prompt_ids = [
            prompt + result.token_ids + prompt[: self.NEXT_TURN_SUFFIX_LENGTH]
            for prompt, result in zip(self.prompt_ids, results, strict=True)
        ]
        next_results = self._check_trainer_vs_sglang_decode(next_prompt_ids)
        if dist.get_rank() == 0:
            for prompt, result in zip(self.prompt_ids, next_results):
                # The cache covers the previous turn's completion too.
                self.assertGreater(result.metrics_inputs.num_cached_tokens, len(prompt))

    def test_sglang_decode_across_model_state_dict_load(self):
        # The trainer's weights are still the ones the generator loaded, and step 10
        # is mid-decode: prefill takes a step or two of the 50 tokens.
        expected = self._generate(self.prompt_ids)
        results = self._generate(self.prompt_ids, load_at_step=10)
        if dist.get_rank() == 0:
            for i, (result, expected_result) in enumerate(zip(results, expected)):
                self.assertEqual(result.token_ids, expected_result.token_ids)
                self._assert_bitwise_equal(
                    f"seq {i}: decode with vs without a load",
                    result.token_logprobs,
                    expected_result.token_logprobs,
                )

    def test_prefill_replays_cuda_graphs(self):
        # The other tests would pass with eager prefill too.
        if self.cuda_graph not in ("breakable", "full"):
            self.skipTest(f"cuda_graph={self.cuda_graph!r} captures no prefill graphs")
        model_runner = self.engine._scheduler.tp_worker.model_runner
        backend = model_runner.prefill_cuda_graph_runner.backend
        replay = backend.replay
        num_replays = 0

        def counting_replay(*args, **kwargs):
            nonlocal num_replays
            num_replays += 1
            return replay(*args, **kwargs)

        backend.replay = counting_replay
        try:
            # Prompts no earlier test cached, so prefill runs over all of them. Three
            # requests: their decode batches of 3 rows replay the 4-row graph (decode
            # capture sizes at BATCH_SIZE 5: 1, 2, 4, 5).
            prompt_ids = [prompt[::-1] for prompt in self.prompt_ids[:3]]
            results = self._generate(prompt_ids)
        finally:
            backend.replay = replay
        self.assertGreater(num_replays, 0)

        # Finished requests carry the forwards' token counts, padding included.
        num_unpadded_tokens = sum(
            result.metrics_inputs.num_engine_unpadded_tokens for result in results
        )
        num_padded_tokens = sum(
            result.metrics_inputs.num_engine_padded_tokens for result in results
        )
        self.assertGreaterEqual(
            num_unpadded_tokens, sum(len(prompt) for prompt in prompt_ids)
        )
        self.assertGreater(num_padded_tokens, num_unpadded_tokens)

    def test_prefill_graphs_capture_linear_extend(self):
        """Prefill graph replays run the GDN or KDA extend inside the graph: no linear
        attention layer breaks the graph to run it eagerly."""
        model_runner = self.engine._scheduler.tp_worker.model_runner
        # Only hybrid models have a linear attention backend.
        linear_backend = getattr(model_runner.attn_backend, "linear_attn_backend", None)
        if (
            self.cuda_graph != "breakable"
            or linear_backend is None
            or not linear_backend.supports_prefill_graph_extend()
        ):
            self.skipTest("no linear attention extend in breakable prefill graphs")
        graph_backend = model_runner.prefill_cuda_graph_runner.backend
        replay, forward_extend = graph_backend.replay, linear_backend.forward_extend
        num_replays = num_eager_extends_in_replays = 0
        in_replay = False

        def counting_replay(*args, **kwargs):
            nonlocal num_replays, in_replay
            num_replays += 1
            in_replay = True
            try:
                return replay(*args, **kwargs)
            finally:
                in_replay = False

        def counting_forward_extend(*args, **kwargs):
            nonlocal num_eager_extends_in_replays
            num_eager_extends_in_replays += in_replay
            return forward_extend(*args, **kwargs)

        graph_backend.replay = counting_replay
        linear_backend.forward_extend = counting_forward_extend
        try:
            # Prompts no other test caches, so prefill runs over all of them.
            self._generate([prompt[::2] for prompt in self.prompt_ids])
        finally:
            graph_backend.replay = replay
            linear_backend.forward_extend = forward_extend
        self.assertGreater(num_replays, 0)
        self.assertEqual(num_eager_extends_in_replays, 0)

    def test_trainer_vs_sglang_decode_after_model_state_dict_load(self):
        # Runs last (unittest orders tests by name): it changes both models' weights.
        logprobs_before = self._trainer_logprobs(self.prompt_ids[0])
        with torch.no_grad():
            for param in self.model.parameters():
                param.mul_(1.01)
        self.assertFalse(
            torch.equal(self._trainer_logprobs(self.prompt_ids[0]), logprobs_before)
        )
        load_trainer_weights(self.engine, self.model, self.precision)
        type(self).policy_version += 1
        self._check_trainer_vs_sglang_decode(self.prompt_ids)


def load_trainer_weights(engine, model, precision) -> None:
    """Load the trainer model's weights into the engine, as a model state dict load."""
    trainer_state_dict = model.state_dict()
    # The trainer sends parameters in the generator's compute dtype, and buffers and
    # preserve_dtype_params in their own.
    own_dtype_keys = {name for name, _ in model.named_buffers()} | {
        name for name, _ in model.named_preserve_dtype_params()
    }
    param_dtype = TORCH_DTYPE_MAP[precision.param_dtype]

    def fetch(state_dict: dict[str, torch.Tensor]) -> list[str]:
        with torch.no_grad():
            for key, tensor in state_dict.items():
                value = trainer_state_dict[key]
                if isinstance(value, DTensor):
                    value = value.full_tensor()
                sent_dtype = value.dtype if key in own_dtype_keys else param_dtype
                assert tensor.dtype == sent_dtype, (key, tensor.dtype, sent_dtype)
                value = value.to(sent_dtype)
                if isinstance(tensor, DTensor):
                    value = distribute_tensor(
                        value, tensor.device_mesh, tensor.placements
                    )
                tensor.copy_(value)
        return list(state_dict)

    engine.load_model_state_dict(fetch)


class TestSGLangBitwiseParityVarlen(SGLangBitwiseParityTestBase):
    """Qwen3-0.6B, trainer TP 2 and generator TP 2."""

    __test__ = True
    config_fn = staticmethod(rl_grpo_qwen3_0_6b_varlen_batch_invariant)

    def test_context_length_limits(self):
        lengths = [self.max_context_length - 1, self.max_context_length]
        requests = [
            EngineRequest(
                request_id=f"{time.monotonic_ns()}-{length}",
                prompt=Prompt(token_ids=self.prompt_ids[0][:1] * length),
                sampling=SamplingConfig(
                    temperature=1.0, max_tokens=self.MAX_GEN_TOKENS, stop_token_ids=[]
                ),
                group_id=i,
                routing_session_id=f"context-{i}",
                arrival_time=time.time(),
            )
            for i, length in enumerate(lengths)
        ]
        for request in requests:
            request.min_policy_version = self.policy_version
        rejected = self.engine.add_requests(requests)
        self.assertEqual(
            [request_id for request_id, _ in rejected], [requests[1].request_id]
        )
        finished = []
        while self.engine.has_unfinished_requests():
            finished.extend(self.engine.step())
        self.assertEqual(
            [result.request_id for result in finished], [requests[0].request_id]
        )
        self.assertEqual(len(finished[0].token_ids), 1)

    def test_aborts_request_with_non_finite_logprob(self):
        # NaN, and bfloat16's min: of the values SGLang clamps a -inf logprob to (with
        # bfloat16 or float32 logits), the one nearest the floor.
        for poison in (float("nan"), torch.finfo(torch.bfloat16).min):
            with self.subTest(poison=poison):
                ns = time.monotonic_ns()
                self._check_aborts_request_with_logprob(
                    poison, request_ids=(f"{ns}-poisoned-0", f"{ns}-poisoned-1")
                )

    def test_abort_spares_request_whose_id_extends_the_aborted_one(self):
        # SGLang aborts every request whose id starts with the given one.
        ns = time.monotonic_ns()
        self._check_aborts_request_with_logprob(
            float("nan"), request_ids=(f"{ns}/request=1", f"{ns}/request=10")
        )

    def _check_aborts_request_with_logprob(
        self, poison: float, *, request_ids: tuple[str, str]
    ) -> None:
        """Two requests; the first one's first increment from SGLang (after
        SGLANG_FORCE_STREAM_INTERVAL tokens) ends in `poison`, standing in for bad
        logits. It returns "abort" with no tokens; the other one finishes. The first
        one stops early, unless the other's id extends its id: then it waits for it."""
        max_tokens = 200
        requests = [
            EngineRequest(
                request_id=request_id,
                prompt=Prompt(token_ids=self.prompt_ids[i]),
                sampling=SamplingConfig(
                    temperature=1.0, max_tokens=max_tokens, stop_token_ids=[]
                ),
                group_id=i,
                routing_session_id=f"poisoned-{request_id}",
                arrival_time=time.time(),
            )
            for i, request_id in enumerate(request_ids)
        ]
        for request in requests:
            request.min_policy_version = self.policy_version
        poisoned_id = requests[0].request_id
        collector = self.engine._output_collector
        receive_tokens = collector._receive_tokens
        num_tokens_sent = {}

        def poisoning_receive_tokens(output):
            for i, request_id in enumerate(output.rids):
                if request_id != poisoned_id:
                    continue
                increment = list(output.output_token_logprobs_val[i])
                if not num_tokens_sent:
                    increment[-1] = poison
                    output.output_token_logprobs_val[i] = increment
                num_tokens_sent[request_id] = num_tokens_sent.get(request_id, 0) + len(
                    increment
                )
            receive_tokens(output)

        collector._receive_tokens = poisoning_receive_tokens
        try:
            self.assertEqual(self.engine.add_requests(requests), [])
            finished = {}
            while self.engine.has_unfinished_requests():
                for result in self.engine.step():
                    self.assertNotIn(result.request_id, finished)
                    finished[result.request_id] = result
        finally:
            collector._receive_tokens = receive_tokens
        poisoned, healthy = (finished[request.request_id] for request in requests)
        self.assertEqual(poisoned.finish_reason, "abort")
        self.assertEqual((poisoned.token_ids, poisoned.token_logprobs), ([], []))
        if not requests[1].request_id.startswith(poisoned_id):
            # Aborted while running: SGLang stopped it long before max_tokens.
            self.assertLess(num_tokens_sent[poisoned_id], max_tokens // 2)
        self.assertNotEqual(healthy.finish_reason, "abort")
        self.assertGreater(len(healthy.token_ids), 0)

    def test_a_session_retries_a_non_finite_turn_without_its_cached_kv(self):
        """Two GRPO siblings send the same prompt; the first one's first output turns NaN.
        Then each sends the prompt again in its session (a retry):

            turn 0   poisoned: "abort"           clean: finishes
            turn 1   poisoned: 0 cached tokens   clean: the prompt's KV cached
        """
        ns = time.monotonic_ns()
        session_ids = (f"{ns}/poisoned", f"{ns}/clean")
        poisoned_id = f"{session_ids[0]}/turn=0"

        def run_turn(turn: int) -> dict[str, FinishedRequest]:
            requests = []
            for session_id in session_ids:
                request = EngineRequest(
                    request_id=f"{session_id}/turn={turn}",
                    prompt=Prompt(token_ids=self.prompt_ids[0]),
                    sampling=SamplingConfig(
                        temperature=1.0,
                        max_tokens=self.MAX_GEN_TOKENS,
                        stop_token_ids=[],
                    ),
                    group_id=0,
                    routing_session_id=session_id,
                    arrival_time=time.time(),
                )
                request.min_policy_version = self.policy_version
                requests.append(request)
            self.assertEqual(self.engine.add_requests(requests), [])
            finished = {}
            while self.engine.has_unfinished_requests():
                for result in self.engine.step():
                    finished[result.request_id.rsplit("/", 1)[0]] = result
            return finished

        collector = self.engine._output_collector
        receive_tokens = collector._receive_tokens

        def poisoning_receive_tokens(output):
            for i, request_id in enumerate(output.rids):
                if request_id == poisoned_id:
                    increment = list(output.output_token_logprobs_val[i])
                    increment[-1] = float("nan")
                    output.output_token_logprobs_val[i] = increment
            receive_tokens(output)

        collector._receive_tokens = poisoning_receive_tokens
        try:
            first = run_turn(0)
        finally:
            collector._receive_tokens = receive_tokens
        self.assertEqual(first[session_ids[0]].finish_reason, "abort")
        self.assertNotEqual(first[session_ids[1]].finish_reason, "abort")

        retry = run_turn(1)
        poisoned, clean = (retry[session_id] for session_id in session_ids)
        self.assertNotEqual(poisoned.finish_reason, "abort")
        self.assertEqual(poisoned.metrics_inputs.num_cached_tokens, 0)
        self.assertGreater(
            clean.metrics_inputs.num_cached_tokens, len(self.prompt_ids[0]) // 2
        )
        self.engine.release_sessions(list(session_ids), [])

    def test_a_request_without_a_session_opens_none(self):
        """The engine loop sends a late request of a released group without a session id.
        SGLang opens no session for it, and the engine keeps none for the group's release:

            routing_session_id "late/0"   SGLang opens "late/0"; the group's release closes it
            routing_session_id None       no session
        """
        # Used by no other test.
        group_id = 10**6

        def open_session_ids() -> set[str]:
            return set(
                self.engine._scheduler.tree_cache.session_refs._session_generations
            )

        def run(request_id: str, routing_session_id: str | None) -> None:
            request = EngineRequest(
                request_id=request_id,
                prompt=Prompt(token_ids=self.prompt_ids[0]),
                sampling=SamplingConfig(
                    temperature=1.0, max_tokens=4, seed=7, stop_token_ids=[]
                ),
                group_id=group_id,
                routing_session_id=routing_session_id,
                arrival_time=time.time(),
            )
            request.min_policy_version = self.policy_version
            self.assertEqual(self.engine.add_requests([request]), [])
            while self.engine.has_unfinished_requests():
                self.engine.step()

        run("live", "late/0")
        self.assertIn("late/0", open_session_ids())
        self.assertEqual(self.engine._group_sessions[group_id], {"late/0"})
        self.engine.release_sessions([], [group_id])
        self.assertNotIn("late/0", open_session_ids())

        num_open_sessions = len(open_session_ids())
        run("late", None)
        self.assertEqual(len(open_session_ids()), num_open_sessions)
        self.assertNotIn(group_id, self.engine._group_sessions)


def _qwen3_moe_debug_tp2_ep2_config() -> Controller.Config:
    """The Qwen3 MoE debug model with EP 2 over TP 2, on both sides."""
    config = rl_grpo_qwen3_moe_debug_varlen_batch_invariant()
    config.trainer = dataclasses.replace(
        config.trainer,
        parallelism=dataclasses.replace(
            config.trainer.parallelism,
            data_parallel_shard_degree=1,
            expert_parallel_degree=2,
        ),
    )
    config.generator = dataclasses.replace(
        config.generator,
        parallelism=InferenceParallelismConfig(
            tensor_parallel_degree=2, expert_parallel_degree=2
        ),
    )
    return config


class TestSGLangBitwiseParityMoEEP(SGLangBitwiseParityTestBase):
    """Qwen3 MoE debug model with random weights, EP 2 over TP 2."""

    __test__ = True
    config_fn = staticmethod(_qwen3_moe_debug_tp2_ep2_config)
    sync_weights_from_trainer = True
    # The all-to-all token dispatcher syncs the host for its split sizes.
    cuda_graph = "none"


class TestSGLangBitwiseParityMoEDPEP(SGLangBitwiseParityTestBase):
    """Qwen3 MoE debug model with random weights, DP 2 x TP 2 with EP 4 across the DP
    ranks (SGLang's attention DP), on 4 GPUs. The base tests give both DP ranks the
    same requests; test_dp_ranks_with_different_requests gives them different ones."""

    __test__ = True
    config_fn = staticmethod(rl_grpo_qwen3_moe_debug_varlen_batch_invariant)
    sync_weights_from_trainer = True
    # The all-to-all token dispatcher syncs the host for its split sizes.
    cuda_graph = "none"

    def test_dp_ranks_with_different_requests(self):
        # DP rank 1 finishes first and runs idle steps while DP rank 0 decodes; each
        # DP rank's results still match the trainer.
        dp_rank = self.engine.data_parallel_rank
        self.assertEqual(self.engine.data_parallel_size, 2)
        prompt_ids = self.prompt_ids if dp_rank == 0 else self.prompt_ids[:1]
        results = self._generate(prompt_ids)
        sequences = [
            prompt + result.token_ids
            for prompt, result in zip(prompt_ids, results, strict=True)
        ]
        trainer_lps = self._trainer_logprobs(sequences)
        for i, (prompt, result) in enumerate(zip(prompt_ids, results)):
            self._assert_bitwise_equal(
                f"DP rank {dp_rank} seq {i}: trainer prefill vs SGLang decode",
                trainer_lps[i][len(prompt) - 1 :],
                result.token_logprobs,
            )


class TestSGLangBitwiseParityGDN(SGLangBitwiseParityTestBase):
    """Qwen3.5 debug model with random weights: GDN state slots across prefill, decode
    and cached prefixes."""

    __test__ = True
    config_fn = staticmethod(qwen3_5_debug_bitwise_config)
    # SGLang cannot capture full prefill graphs of linear attention models.
    cuda_graph = "breakable"
    sync_weights_from_trainer = True
    # Tests 4 and 5 then cover the reset path (retract, flush, continue).
    reset_kv_cache_on_model_state_dict_load = True
    # Admission counts an idle session's states only with SGLang's cap per prefix-tree path set.
    extra_server_args = {"mamba_max_states_per_path": 2}

    def test_runs_on_unified_memory(self):
        """The engine runs GDN models on SGLang's unified pool, not on separate KV
        and state pools."""
        from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator

        self.assertIsInstance(
            self.engine._scheduler.token_to_kv_pool_allocator, ChainAllocator
        )

    def test_kv_cache_capacity_needs_the_states_cap(self):
        """Without SGLang's cap on the states per prefix-tree path (-1, its default),
        `kv_cache_capacity()` can't bound an idle session's states, so it raises."""
        uncapped = SimpleNamespace(mamba_max_states_per_path=-1)
        with mock.patch.object(self.engine._scheduler, "server_args", uncapped):
            with self.assertRaisesRegex(ValueError, "mamba_max_states_per_path"):
                self.engine.kv_cache_capacity()

    def test_kv_cache_capacity_bounds_what_sglang_holds(self):
        """The GDN states 2 sessions of one group keep stay within `kv_cache_capacity()`'s
        charge, over 3 turns. Session 0's third prompt rewrites its last reply (as stripped
        thinking would); session 1's extends its history:

            idle     states on each session's path <= num_idle_states, a shared one counted on each
            running  state slots in use <= num_running_states per session
            turn 1+  each turn resumes from the deepest state on its prompt's path
        """
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        capacity = self.engine.kv_cache_capacity()
        scheduler = self.engine._scheduler
        tree_cache = scheduler.tree_cache
        state_slots = scheduler.token_to_kv_pool_allocator.state_slots

        def state_paths() -> list[tuple[int, ...]]:
            """The tokens from the root to each tree node holding a GDN state on the GPU."""
            paths, stack = [], [(tree_cache.tree_core.root_node, ())]
            while stack:
                node, path = stack.pop()
                for child in node.children.values():
                    child_path = path + tuple(child.key.token_ids)
                    if child.component_data[ComponentType.MAMBA].value is not None:
                        paths.append(child_path)
                    stack.append((child, child_path))
            return paths

        def is_on(state_path: tuple[int, ...], token_ids: list[int]) -> bool:
            return tuple(token_ids[: len(state_path)]) == state_path

        def wait_for_host_backups() -> None:
            # HiCache: the per-path cap skips states whose host backup is pending.
            with scheduler.device_module.StreamContext(scheduler.schedule_stream):
                tree_cache.writing_check(write_back=True)

        # Start from an empty tree, so only this test's sessions hold states.
        wait_for_host_backups()
        with scheduler.device_module.StreamContext(scheduler.schedule_stream):
            tree_cache.evict(EvictParams(num_tokens=10**9, mamba_num=10**9))
        self.assertEqual(tree_cache.total_size(), (0, 0))
        num_slots_before = state_slots.size - state_slots.available_size()

        # Other tests' group ids are prompt indices.
        group_id = len(self.prompt_ids)
        # SGLang caches states at multiples of this interval. Replies span 2, so each turn
        # caches one at its prompt's end and one at its reply's end.
        num_reply_tokens = 2 * scheduler.server_args.mamba_track_interval
        shared_prompt = self.prompt_ids[0]
        suffix = shared_prompt[: self.NEXT_TURN_SUFFIX_LENGTH]
        prompts = [shared_prompt, shared_prompt]
        for turn in range(3):
            resume_depths = [
                max(
                    (len(path) for path in state_paths() if is_on(path, prompt)),
                    default=0,
                )
                for prompt in prompts
            ]
            requests = []
            for i, prompt in enumerate(prompts):
                request = EngineRequest(
                    request_id=f"capacity-{turn}-{i}",
                    prompt=Prompt(token_ids=prompt),
                    sampling=SamplingConfig(
                        temperature=1.0,
                        max_tokens=num_reply_tokens,
                        seed=2000 + 10 * turn + i,
                        stop_token_ids=[],
                    ),
                    group_id=group_id,
                    routing_session_id=f"capacity/{i}",
                    arrival_time=time.time(),
                )
                request.min_policy_version = self.policy_version
                requests.append(request)
            self.assertEqual(self.engine.add_requests(requests), [])

            # While the calls run. A rewritten reply's old branch lies on no prompt's
            # path, and the charge doesn't count it.
            finished = {}
            while self.engine.has_unfinished_requests():
                for result in self.engine.step():
                    finished[result.request_id] = result
                num_off_path = sum(
                    not any(is_on(path, prompt) for prompt in prompts)
                    for path in state_paths()
                )
                num_slots = state_slots.size - state_slots.available_size()
                self.assertLessEqual(
                    num_slots - num_slots_before - num_off_path,
                    len(prompts) * capacity.num_running_states,
                )
            results = [finished[request.request_id] for request in requests]

            # Turn 0's second request may reuse the first one's prompt in the same batch.
            if turn > 0 and dist.get_rank() == 0:
                self.assertEqual(
                    [result.metrics_inputs.num_cached_tokens for result in results],
                    resume_depths,
                )

            # Idle between turns.
            histories = [
                prompt + result.token_ids
                for prompt, result in zip(prompts, results, strict=True)
            ]
            wait_for_host_backups()
            paths = state_paths()
            for history in histories:
                self.assertLessEqual(
                    sum(is_on(path, history) for path in paths),
                    capacity.num_idle_states,
                )

            # Session 0's third prompt keeps half of its last reply.
            if turn == 1:
                last_reply = results[0].token_ids
                histories[0] = prompts[0] + last_reply[: len(last_reply) // 2]
            prompts = [history + suffix for history in histories]
        self.engine.release_sessions([], [group_id])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSGLangBitwiseParityGDNHiCache(TestSGLangBitwiseParityGDN):
    """``TestSGLangBitwiseParityGDN`` with HiCache backing KV and GDN states up to
    host memory."""

    extra_server_args = {
        "mamba_max_states_per_path": 2,
        "enable_hierarchical_cache": True,
        "hicache_size": 8,
    }

    def test_trainer_vs_sglang_decode_after_host_load_back(self):
        """Test 3 with the previous turns evicted from GPU memory, so the next turns
        load their KV and GDN states back from host memory into the unified pool."""
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        results = self._generate(self.prompt_ids)
        scheduler = self.engine._scheduler
        tree_cache = scheduler.tree_cache
        with scheduler.device_module.StreamContext(scheduler.schedule_stream):
            # Wait for the host backups, then drop every GPU copy.
            tree_cache.writing_check(write_back=True)
            tree_cache.evict(EvictParams(num_tokens=10**9, mamba_num=10**9))
        self.assertEqual(tree_cache.total_size(), (0, 0))
        next_prompt_ids = [
            prompt + result.token_ids + prompt[: self.NEXT_TURN_SUFFIX_LENGTH]
            for prompt, result in zip(self.prompt_ids, results, strict=True)
        ]
        next_results = self._check_trainer_vs_sglang_decode(next_prompt_ids)
        if dist.get_rank() == 0:
            for prompt, result in zip(self.prompt_ids, next_results, strict=True):
                num_cached_tokens = result.metrics_inputs.num_cached_tokens
                self.assertGreater(num_cached_tokens, len(prompt))
                # Every cached token came back from host memory.
                self.assertEqual(
                    result.metrics_inputs.num_external_cached_tokens, num_cached_tokens
                )


def _qwen3_5_debug_tp1_config() -> Controller.Config:
    """The Qwen3.5 debug recipe at TP 1 on both sides, outside batch-invariant mode."""
    config = rl_grpo_qwen3_5_debug_varlen()
    trainer_parallelism = ParallelismConfig()
    generator_parallelism = InferenceParallelismConfig()
    trainer_model, generator_model = build_rl_model_configs(
        build_qwen3_5_model_config,
        "debugmodel",
        seq_len=config.trainer.model.max_context_length,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    config.trainer = dataclasses.replace(
        config.trainer, model=trainer_model, parallelism=trainer_parallelism
    )
    config.generator = dataclasses.replace(
        config.generator, model=generator_model, parallelism=generator_parallelism
    )
    return config


class TestSGLangFp8KVCacheGDNHiCache(TestSGLangBitwiseParityGDNHiCache):
    """``TestSGLangBitwiseParityGDNHiCache`` with an fp8 KV cache, on one GPU: a smoke test
    of SGLang's fp8 path (the pool dtype, the q cast, HiCache's copies of fp8 KV).

    fp8 runs outside batch-invariant mode, and attention runs FA4's fp8 forward, which the
    trainer does not run: SGLang's logprobs match the trainer's within a tolerance, and
    SGLang's own results may change with the batch. The bound catches garbage KV, not a
    wrong scale: this random-weight model's attention is flat, so a k descale of 2 gives
    about 5e-3. test_sglang_fp8_attention.py checks the kernel's numerics.
    """

    config_fn = staticmethod(_qwen3_5_debug_tp1_config)
    kv_cache_dtype = "fp8"
    # The bound on the mean |trainer - SGLang| logprob of a sequence's sampled tokens; fp8
    # gives about 2e-3 on this model.
    MAX_MEAN_ABS_DIFF = 0.01

    def test_runs_on_fp8_kv_pool(self):
        model_runner = self.engine._scheduler.tp_worker.model_runner
        self.assertEqual(model_runner.kv_cache_dtype, torch.float8_e4m3fn)

    def test_sglang_decode_batch_invariance(self):
        self.skipTest("fp8 runs outside batch-invariant mode")

    def test_sglang_decode_across_model_state_dict_load(self):
        self.skipTest(
            "fp8 runs outside batch-invariant mode: recomputed KV may change the tokens"
        )

    def _assert_trainer_logprobs_match(self, name, trainer_logprobs, sglang_logprobs):
        trainer_logprobs = torch.as_tensor(trainer_logprobs, dtype=torch.float32).cpu()
        sglang_logprobs = torch.as_tensor(sglang_logprobs, dtype=torch.float32).cpu()
        self.assertEqual(trainer_logprobs.shape, sglang_logprobs.shape, name)
        abs_diff = (trainer_logprobs - sglang_logprobs).abs()
        print(
            f"  {name}: mean |diff| {abs_diff.mean().item():.2e}, "
            f"max {abs_diff.max().item():.2e}"
        )
        self.assertLess(abs_diff.mean().item(), self.MAX_MEAN_ABS_DIFF, name)


MTP_MODEL_ENV = "TORCHTITAN_QWEN3_5_0_8B_HF_PATH"


def _qwen3_5_0_8b_tp1_config() -> Controller.Config:
    """Qwen3.5-0.8B's checkpoint (``TORCHTITAN_QWEN3_5_0_8B_HF_PATH``), whose mtp.* weights
    the drafts use, at TP 1 on both sides, outside batch-invariant mode."""
    config = rl_grpo_qwen3_5_9b_varlen()
    trainer_parallelism = ParallelismConfig(data_parallel_shard_degree=1)
    generator_parallelism = InferenceParallelismConfig()
    trainer_model, generator_model = build_rl_model_configs(
        build_qwen3_5_model_config,
        "0.8B",
        seq_len=4096,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    config.hf_assets_path = os.environ[MTP_MODEL_ENV]
    config.trainer = dataclasses.replace(
        config.trainer, model=trainer_model, parallelism=trainer_parallelism
    )
    config.generator = dataclasses.replace(
        config.generator, model=generator_model, parallelism=generator_parallelism
    )
    return config


@unittest.skipUnless(MTP_MODEL_ENV in os.environ, f"set {MTP_MODEL_ENV}")
class TestSGLangMTPFp8KVCacheGDNHiCache(TestSGLangFp8KVCacheGDNHiCache):
    """``TestSGLangFp8KVCacheGDNHiCache`` with 3 MTP drafts per decode step, on
    Qwen3.5-0.8B's checkpoint: HiCache backs up the drafter's KV with the model's
    (SGLang's packed MTP host pool), and a host load-back resumes the drafts.

    Drafts change the decode kernels (SGLang's verify kernels), so logprobs match the
    trainer's within a tolerance, as in test_sglang_mtp.py.
    """

    config_fn = staticmethod(_qwen3_5_0_8b_tp1_config)
    num_speculative_tokens = 3
    # The checkpoint's weights on both sides.
    sync_weights_from_trainer = False
    # SGLang splits hicache_size between the host KV and state pools by their GPU pools'
    # bytes, and a node whose state finds no host slot is not backed up at all. Both GPU
    # pools are cut, so 8 GB gives ~370 host state slots (2 with SGLang's own sizes).
    extra_server_args = {
        **TestSGLangFp8KVCacheGDNHiCache.extra_server_args,
        "max_mamba_cache_size": 32,
        "max_total_tokens": 8192,
    }
    # fp8 KV on this checkpoint: most sequences give ~5e-4, one of 5 up to 0.077, with
    # drafts on or off.
    MAX_MEAN_ABS_DIFF = 0.15
    # Measured 0.145 with drafts, 0.143 without: the low-probability entries round apart.
    MAX_MEAN_ABS_TOPK_DIFF = 0.3

    def test_runs_on_unified_memory(self):
        self.skipTest("with drafts, the engine runs SGLang's separate state pool")

    def test_trainer_vs_sglang_topk_logprobs(self):
        """One top-k row per generated token; the top-k logprobs match the trainer's
        within MAX_MEAN_ABS_TOPK_DIFF."""
        results = self._generate(
            self.prompt_ids, num_topk_logprobs=self.NUM_TOPK_LOGPROBS
        )
        sequences = [
            prompt + result.token_ids
            for prompt, result in zip(self.prompt_ids, results, strict=True)
        ]
        trainer_topk = self._trainer_topk_logprobs(
            sequences,
            prompt_lengths=[len(prompt) for prompt in self.prompt_ids],
            topk_token_ids=[result.topk_token_ids for result in results],
        )
        if dist.get_rank() == 0:
            for i, (result, expected) in enumerate(zip(results, trainer_topk)):
                self.assertEqual(
                    result.topk_token_ids.shape,
                    (len(result.token_ids), self.NUM_TOPK_LOGPROBS),
                )
                abs_diff = (
                    expected.float().cpu() - torch.from_numpy(result.topk_logprobs)
                ).abs()
                print(
                    f"  seq {i}: trainer prefill vs SGLang decode top-k: mean |diff| "
                    f"{abs_diff.mean().item():.2e}, max {abs_diff.max().item():.2e}"
                )
                self.assertLess(
                    abs_diff.mean().item(), self.MAX_MEAN_ABS_TOPK_DIFF, f"seq {i}"
                )


def _debug_model_config(
    build_model_config, *, expert_parallel_degree: int = 1, **kwargs
) -> Controller.Config:
    """A model's debug flavor at TP 2 on both sides, in the batch-invariant Qwen3 MoE
    debug recipe."""
    config = rl_grpo_qwen3_moe_debug_varlen_batch_invariant()
    trainer_parallelism = dataclasses.replace(
        config.trainer.parallelism,
        data_parallel_shard_degree=1,
        expert_parallel_degree=expert_parallel_degree,
    )
    generator_parallelism = InferenceParallelismConfig(
        tensor_parallel_degree=2, expert_parallel_degree=expert_parallel_degree
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        "debugmodel",
        seq_len=2048,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
        **kwargs,
    )
    # Local compile regions do not support batch-invariant mode.
    for model_config in (trainer_model, generator_model):
        model_config.local_compile.regions = []
    config.trainer = dataclasses.replace(
        config.trainer, model=trainer_model, parallelism=trainer_parallelism
    )
    config.generator = dataclasses.replace(
        config.generator, model=generator_model, parallelism=generator_parallelism
    )
    return config


class TestSGLangBitwiseParitySlidingWindow(SGLangBitwiseParityTestBase):
    """Muse Glimmer debug model with random weights, 128-token windows: of the 60- to
    150-token prompts with 50 generated tokens, one exceeds a window in prefill and
    three during decode."""

    __test__ = True
    config_fn = staticmethod(
        functools.partial(
            _debug_model_config,
            build_muse_glimmer_model_config,
            # Its lm_head soft-caps the logits, which the fp32 lm_head does not.
            fp32_lm_head=False,
        )
    )
    sync_weights_from_trainer = True


class TestSGLangBitwiseParityMLA(SGLangBitwiseParityTestBase):
    """DeepSeek V3 debug model with random weights: MLA, whose per-head K/V SGLang
    caches, with EP 2 over TP 2."""

    __test__ = True
    config_fn = staticmethod(
        functools.partial(
            _debug_model_config,
            build_deepseek_v3_model_config,
            expert_parallel_degree=2,
        )
    )
    sync_weights_from_trainer = True
    # The all-to-all token dispatcher syncs the host for its split sizes.
    cuda_graph = "none"


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0),
    "Batch-invariant Attention Gym KDA uses fixed-tile TMA kernels (SM90+)",
)
class TestSGLangBitwiseParityKDA(SGLangBitwiseParityTestBase):
    """Kimi K3 debug model with random weights: KDA state slots, with Attention Gym's
    replay state of each slot's unfinished 64-token chunk, and MLA. One GPU, as
    test_bitwise_parity's vLLM Kimi K3 class. This class covers KDA decode with replay
    state in CUDA graphs; TestSGLangBitwiseParityKDADPEP covers the TP-sharded replay
    state, without CUDA graphs.
    """

    __test__ = True
    config_fn = staticmethod(kimi_k3_debug_bitwise_config)
    # SGLang cannot capture full prefill graphs of linear attention models.
    cuda_graph = "breakable"
    sync_weights_from_trainer = True
    # Chunked prefill off the 64-token grid: SGLang's prefix cache then snapshots KDA
    # states mid-chunk, with replay state (TorchTitanKDAAttnBackend).
    max_num_batched_tokens = 100

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # The RL trainer's forward runs in training mode (as test_bitwise_parity's
        # KimiK3BitwiseParityTestBase); for the MoE, it only adds load-balancing
        # statistics.
        cls.model.train()


def _kimi_k3_debug_dp2_tp2_ep4_config() -> Controller.Config:
    """The batch-invariant Kimi K3 debug recipe (KDA, MLA and MoE layers) at
    DP 2 x TP 2, EP 4, on both sides."""
    config = rl_grpo_kimi_k3_debug_varlen_batch_invariant()
    trainer_parallelism = dataclasses.replace(
        config.trainer.parallelism,
        data_parallel_shard_degree=2,
        tensor_parallel_degree=2,
        expert_parallel_degree=4,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=2, tensor_parallel_degree=2, expert_parallel_degree=4
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_kimi_k3_model_config,
        "debugmodel",
        seq_len=config.trainer.model.max_context_length,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    # Local compile regions do not support batch-invariant mode.
    for model_config in (trainer_model, generator_model):
        model_config.local_compile.regions = []
    config.trainer = dataclasses.replace(
        config.trainer, model=trainer_model, parallelism=trainer_parallelism
    )
    config.generator = dataclasses.replace(
        config.generator, model=generator_model, parallelism=generator_parallelism
    )
    return config


class TestSGLangBitwiseParityKDADPEP(
    TestSGLangBitwiseParityKDA, TestSGLangBitwiseParityMoEDPEP
):
    """The Kimi K3 debug model at DP 2 x TP 2, EP 4 across the DP ranks, on 4 GPUs:
    KDA's TP-sharded replay state, and an idle DP rank's linear attention steps."""

    config_fn = staticmethod(_kimi_k3_debug_dp2_tp2_ep4_config)
    # The all-to-all token dispatcher syncs the host for its split sizes.
    cuda_graph = "none"


def _with_dist_moe(config: Controller.Config) -> Controller.Config:
    """``config`` with Dist-MoE experts on both sides."""
    from torchtitan.config.transform.dist_moe import DistMoeTransform

    # The most rows a rank can receive: every EP rank's tokens.
    config.generator.dist_moe_runtime = DistMoeRuntime.Config(
        scratch_capacity_factor=float(
            config.generator.parallelism.expert_parallel_degree
        ),
        inference=True,
    )
    config.trainer = apply_transforms(config.trainer, [DistMoeTransform()])
    config.generator = apply_transforms(config.generator, [DistMoeTransform()])
    return config


def _qwen3_moe_debug_dist_moe_tp2_ep2_config() -> Controller.Config:
    """``_qwen3_moe_debug_tp2_ep2_config`` with Dist-MoE experts on both sides."""
    return _with_dist_moe(_qwen3_moe_debug_tp2_ep2_config())


def _qwen3_moe_debug_dist_moe_dp2_tp2_ep4_config() -> Controller.Config:
    """The Qwen3 MoE debug recipe (DP 2 x TP 2, EP 4) with Dist-MoE experts on both
    sides."""
    return _with_dist_moe(rl_grpo_qwen3_moe_debug_varlen_batch_invariant())


@unittest.skipUnless(
    importlib.util.find_spec("dist_moe") is not None,
    "requires the optional dist_moe package",
)
class TestSGLangBitwiseParityDistMoE(SGLangBitwiseParityTestBase):
    """Dist-MoE experts, EP 2 over TP 2, with SGLang's CUDA graphs.

    The trainer runs forward only, with an inference runtime of its own, which takes
    no parameters that require gradients.
    """

    __test__ = True
    config_fn = staticmethod(_qwen3_moe_debug_dist_moe_tp2_ep2_config)
    sync_weights_from_trainer = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model.requires_grad_(False)
        cls.trainer_dist_moe_runtime = cls.config_fn().generator.dist_moe_runtime.build(
            model_parts=[cls.model],
            parallelism_context=cls.parallelism_context,
            device=cls.device,
            # The longest trainer batch: test_trainer_vs_sglang_decode_after_cached_turn's.
            num_tokens_per_microbatch_per_dp_rank=cls.BATCH_SIZE
            * (
                cls.PROMPT_LENGTH + 2 * cls.MAX_GEN_TOKENS + cls.NEXT_TURN_SUFFIX_LENGTH
            ),
            pp_schedule=None,
        )

    def _before_trainer_forward(self, sequences: list[list[int]]) -> None:
        num_tokens = sum(len(sequence) for sequence in sequences)
        # Every EP rank passes the same count. With DP, the EP group spans the DP
        # ranks, whose batches can differ in size: take the largest.
        num_local_tokens = torch.tensor(
            [num_tokens // self.parallelism_context.tp], device=self.device
        )
        dist.all_reduce(num_local_tokens, op=dist.ReduceOp.MAX)
        self.trainer_dist_moe_runtime.set_num_local_input_tokens_per_call(
            int(num_local_tokens.item())
        )


class TestSGLangBitwiseParityDistMoEDPEP(
    TestSGLangBitwiseParityDistMoE, TestSGLangBitwiseParityMoEDPEP
):
    """Dist-MoE experts at DP 2 x TP 2, EP 4 across the DP ranks, with SGLang's CUDA
    graphs, on 4 GPUs: covers the Dist-MoE count of the largest DP rank and an idle
    DP rank's steps in CUDA graphs."""

    config_fn = staticmethod(_qwen3_moe_debug_dist_moe_dp2_tp2_ep4_config)
    cuda_graph = "full"
