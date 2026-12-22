# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`VLLMSessionRequests` on vLLM's real LLMEngine, scheduler and KV cache manager, with a fake model on CPU.

The fake model is a hybrid: one attention group and one recurrent-state group (Gated DeltaNet), with
16-token blocks. It writes into each block what a real model would, and checks at each step that a
request's blocks hold exactly the request's own tokens (`_FakeExecutor`)."""

import json
import random
from concurrent.futures import Future
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from renderers import PlaceholderRange

from torchtitan.rl.generator.types import (
    EngineRequest,
    FinishedRequest,
    RequestSampling,
)
from torchtitan.rl.generator.vllm.config import SimpleCPUKVOffloadConfig
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan.rl.generator.vllm.session_kv_holder import VLLMSessionKVHolder
from torchtitan.rl.generator.vllm.session_requests import VLLMSessionRequests
from torchtitan.rl.rollout.types import Prompt
from vllm import LLMEngine
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.executor import Executor
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput

BLOCK = 16
STOP = 7


@dataclass
class _WorkerRequest:
    """What the worker keeps per request."""

    token_ids: list[int]
    num_prompt_tokens: int
    num_computed_tokens: int
    block_ids: list[list[int]]  # [attention, recurrent state][block]


class _FakeExecutor(Executor):
    """Runs a fake hybrid model, and checks the blocks it reads.

        attention block    per position, the tokens up to it    (written again: the same)
        state block        the tokens the state has consumed    (a token that runs twice shows)

    Reading a block that holds anything but the request's own tokens fails the test."""

    # Prompt -> the reply the model samples for it.
    replies: dict[tuple[int, ...], list[int]]

    def _init_executor(self) -> None:
        self.requests: dict[str, _WorkerRequest] = {}
        self.kv: dict[tuple[int, int], tuple[int, ...]] = {}
        self.states: dict[int, tuple[int, ...]] = {}
        self.replies = {}
        # Per step, the token range each request computes.
        self.steps: list[list[tuple[int, int]]] = []
        self.num_preempted = 0

    def get_kv_cache_layer_configs(self):
        attention = FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float16
            )
        )
        state = MambaManager.layer_config(
            MambaSpec(
                block_size=BLOCK,
                shapes=((4, 8),),
                dtypes=(torch.float16,),
                page_size_padded=attention.spec.page_size_bytes,
            ),
            enable_prefix_caching=True,
        )
        return [{"attention": attention, "gdn": state}]

    def determine_available_memory(self) -> list[int]:
        return [1 << 30]

    def get_supported_kv_cache_layouts(self) -> list[list[str]]:
        return [["LBNHC"]]

    @property
    def supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def collective_rpc(self, method, *args, **kwargs):
        return []

    def check_health(self) -> None:
        pass

    def execute_model(self, scheduler_output, non_block: bool = False):
        for request_id in (
            scheduler_output.finished_req_ids | scheduler_output.preempted_req_ids
        ):
            self.requests.pop(request_id, None)
        self.num_preempted += len(scheduler_output.preempted_req_ids)

        for new in scheduler_output.scheduled_new_reqs:
            self.requests[new.req_id] = _WorkerRequest(
                token_ids=list(new.prefill_token_ids),
                num_prompt_tokens=new.prompt_len,
                num_computed_tokens=new.num_computed_tokens,
                block_ids=[list(block_ids) for block_ids in new.block_ids],
            )
        # vLLM's worker has one slot per request.
        assert len(self.requests) <= self.scheduler_config.max_num_seqs

        cached = scheduler_output.scheduled_cached_reqs
        for request_id, num_computed_tokens, new_block_ids in zip(
            cached.req_ids, cached.num_computed_tokens, cached.new_block_ids
        ):
            request = self.requests[request_id]
            assert request.num_computed_tokens == num_computed_tokens
            for block_ids, new_ids in zip(request.block_ids, new_block_ids or ()):
                block_ids.extend(new_ids)

        if scheduler_output.num_scheduled_tokens:
            self.steps.append([])
        sampled = []
        for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            sampled.append(self._run(self.requests[request_id], num_tokens))
        self._output = ModelRunnerOutput(
            req_ids=list(scheduler_output.num_scheduled_tokens),
            sampled_token_ids=sampled,
            logprobs=LogprobsLists(
                logprob_token_ids=np.array([[ids[0] if ids else 0] for ids in sampled]),
                logprobs=np.zeros((len(sampled), 1), dtype=np.float32),
                sampled_token_ranks=np.ones(len(sampled), dtype=np.int64),
            ),
        )
        return self._result(None if sampled else self._output, non_block)

    def sample_tokens(self, grammar_output, non_block: bool = False):
        return self._result(self._output, non_block)

    @staticmethod
    def _result(output, non_block: bool):
        if not non_block:
            return output
        future = Future()
        future.set_result(output)
        return future

    def _run(self, request: _WorkerRequest, num_tokens: int) -> list[int]:
        """Compute the request's next `num_tokens`; return the sampled token once the prompt is done."""
        start = request.num_computed_tokens
        end = start + num_tokens
        tokens = tuple(request.token_ids)
        self.steps[-1].append((start, end))
        attention_ids, state_ids = request.block_ids

        # ======== Read ========
        for position in range(start):
            key = (attention_ids[position // BLOCK], position % BLOCK)
            assert self.kv[key] == tokens[: position + 1]
        if start > 0:
            assert self.states[state_ids[(start - 1) // BLOCK]] == tokens[:start]

        # ======== Write ========
        for position in range(start, end):
            key = (attention_ids[position // BLOCK], position % BLOCK)
            self.kv[key] = tokens[: position + 1]
        self.states[state_ids[(end - 1) // BLOCK]] = tokens[:end]

        request.num_computed_tokens = end
        if end < len(tokens):
            return []

        # The step after a stop token samples too; vLLM drops it.
        reply = self.replies[tokens[: request.num_prompt_tokens]]
        num_sampled = end - request.num_prompt_tokens
        token = reply[num_sampled] if num_sampled < len(reply) else 0
        request.token_ids.append(token)
        return [token]


class _Engine:
    """A `VLLMEngine` whose model is `_FakeExecutor`, and the turns its sessions run."""

    def __init__(
        self,
        tmp_path,
        *,
        holder: str | None = "requests",
        num_blocks: int = 1000,
        max_num_seqs: int = 8,
        max_num_batched_tokens: int = 256,
        max_model_len: int = 1024,
        watermark: float = 0.1,
        async_scheduling: bool = True,
        async_scheduling_depth: int = 2,
    ) -> None:
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "vocab_size": 1 << 20,
                    "hidden_size": 8,
                    "intermediate_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "max_position_embeddings": max_model_len,
                }
            )
        )
        vllm_config = VllmConfig(
            model_config=ModelConfig(
                model=str(tmp_path), skip_tokenizer_init=True, dtype="float16"
            ),
            cache_config=CacheConfig(
                block_size=BLOCK,
                enable_prefix_caching=True,
                num_gpu_blocks_override=num_blocks,
                prefix_cache_retention_interval=None,
            ),
            scheduler_config=SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                max_model_len=max_model_len,
                is_encoder_decoder=False,
                enable_chunked_prefill=True,
                policy="priority",
                watermark=watermark,
                async_scheduling=async_scheduling,
                async_scheduling_depth=async_scheduling_depth,
                scheduler_cls=(
                    "torchtitan.rl.generator.vllm.session_requests.create_session_scheduler"
                    if holder == "requests"
                    else None
                ),
            ),
            device_config=DeviceConfig(device="cpu"),
        )
        llm_engine = LLMEngine(vllm_config, _FakeExecutor, log_stats=False)
        self.scheduler = llm_engine.engine_core.engine_core.scheduler
        self.model: _FakeExecutor = llm_engine.model_executor

        self.engine = VLLMEngine.__new__(VLLMEngine)
        self.engine._engine = llm_engine
        self.engine._uses_kv_offload = self.engine._coordinate_kv_offload = False
        self.engine._reset_kv_cache_on_model_state_dict_load = False
        self.engine._session_kv_holder = None
        if holder == "requests":
            self.engine._session_kv_holder = VLLMSessionRequests.Config().build(
                engine=llm_engine
            )
        elif holder == "blocks":
            self.engine._session_kv_holder = VLLMSessionKVHolder.Config().build(
                scheduler=self.scheduler
            )
        self.sessions = self.engine._session_kv_holder
        self.num_requests = 0
        self.num_free_blocks_at_start = self.num_free_blocks

    @property
    def num_free_blocks(self) -> int:
        return self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    def add_turn(
        self,
        session_id: str,
        prompt: list[int],
        reply: list[int],
        *,
        group_id: int = 0,
        version: int = 0,
        max_tokens: int | None = None,
    ) -> str:
        """Add one turn, whose reply will be `reply`. It ends on `STOP`, or at its length."""
        self.model.replies[tuple(prompt)] = reply
        self.num_requests += 1
        request = EngineRequest(
            request_id=f"{session_id}/request={self.num_requests}",
            prompt=Prompt(token_ids=prompt),
            sampling=RequestSampling(
                max_tokens=max_tokens or len(reply) + (reply[-1] == STOP),
                stop_token_ids=[STOP],
                num_topk_logprobs=0,
                seed=None,
            ),
            group_id=group_id,
            routing_session_id=session_id,
            arrival_time=float(self.num_requests),
        )
        request.min_policy_version = version
        assert self.engine.add_requests([request]) == []
        return request.request_id

    def run(self) -> dict[str, FinishedRequest]:
        """Step until every turn has ended."""
        finished = {}
        num_steps = 0
        while self.engine.has_unfinished_requests():
            num_steps += 1
            assert num_steps < 2000, "the engine is stuck"
            finished.update(
                (request.request_id, request) for request in self.engine.step()
            )
        return finished

    def run_turn(self, *args, **kwargs) -> tuple[FinishedRequest, list]:
        """Run one turn alone. Returns it, and the token range of each of its prefill steps."""
        num_steps = len(self.model.steps)
        request_id = self.add_turn(*args, **kwargs)
        finished = self.run()[request_id]
        ranges = [
            token_range for step in self.model.steps[num_steps:] for token_range in step
        ]
        num_prompt_tokens = len(args[1])
        return finished, [r for r in ranges if r[0] < num_prompt_tokens]


def _tokens(start: int, count: int) -> list[int]:
    return list(range(1000 + start, 1000 + start + count))


PROMPT = _tokens(0, 50)
REPLY = [*_tokens(100, 7), STOP]
NEW_TOKENS = _tokens(200, 5)


@pytest.mark.parametrize("holder", [None, "blocks", "requests"])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("reply_ends", ["stop token", "length", "both at once"])
def test_a_turn_computes_only_its_new_tokens(
    tmp_path, holder, async_scheduling, reply_ends
) -> None:
    """Prompt 50, reply 8, then 5 new tokens. A request per turn starts from the block boundary at 48."""
    engine = _Engine(tmp_path, holder=holder, async_scheduling=async_scheduling)
    reply = _tokens(100, 8) if reply_ends == "length" else REPLY
    second_reply = [*_tokens(300, 5), STOP]

    max_tokens = 20 if reply_ends == "stop token" else len(reply)
    first, _ = engine.run_turn("s", PROMPT, reply, max_tokens=max_tokens)
    second, prefill = engine.run_turn("s", [*PROMPT, *reply, *NEW_TOKENS], second_reply)

    assert first.token_ids == reply and second.token_ids == second_reply
    if holder != "requests":
        assert prefill == [(48, 63)]
    elif async_scheduling and reply_ends == "stop token":
        # The step after the stop token already ran it: the state counts it, so it can't run again.
        assert prefill == [(58, 63)]
    else:
        # No step ran the reply's last token yet.
        assert prefill == [(57, 63)]
    assert second.metrics_inputs.num_cached_tokens == prefill[0][0]


def _run_random_sessions(engine: _Engine, rng: random.Random) -> int:
    """Run 12 sessions of 4 turns, with random lengths and arrivals, and check every reply. Returns how many
    turns went on in their session's request."""
    prompts = {f"s{i}": _tokens(10_000 * i, rng.randint(5, 60)) for i in range(12)}
    num_turns_left = dict.fromkeys(prompts, 4)
    running: dict[str, tuple[str, list[int]]] = {}  # request id -> (session, reply)
    ready = list(prompts)
    num_resumed_turns = 0

    for step in range(5000):
        if not ready and not running:
            break
        # Turns come in bursts, which fill the blocks. In between, most sessions idle and then go on.
        arrival_rate = 0.5 if step // 100 % 2 == 0 else 0.05
        rng.shuffle(ready)
        while ready and rng.random() < arrival_rate:
            session_id = ready.pop()
            reply = [rng.randrange(1000, 1 << 19) for _ in range(rng.randint(1, 100))]
            reply += [STOP] if rng.random() < 0.7 else []
            num_sessions = engine.sessions.num_sessions
            request_id = engine.add_turn(
                session_id,
                prompts[session_id],
                reply,
                group_id=int(session_id[1:]) // 4,
            )
            num_resumed_turns += (
                num_turns_left[session_id] < 4
                and engine.sessions.num_sessions == num_sessions
            )
            running[request_id] = (session_id, reply)

        for finished in engine.engine.step():
            session_id, reply = running.pop(finished.request_id)
            assert finished.token_ids == reply
            num_new_tokens = rng.randint(1, 60)
            prompts[session_id] += reply + [
                rng.randrange(1000, 1 << 19) for _ in range(num_new_tokens)
            ]
            num_turns_left[session_id] -= 1
            if num_turns_left[session_id] > 0:
                ready.append(session_id)
            else:
                engine.engine.release_sessions([session_id], [])

    assert set(num_turns_left.values()) == {0}
    return num_resumed_turns


@pytest.mark.parametrize("seed", range(6))
def test_sessions_under_pressure_keep_every_token_right(tmp_path, seed) -> None:
    """12 sessions share too few blocks: turns resume, sessions get evicted, and vLLM preempts requests.
    `_FakeExecutor` checks every block read. At the end nothing is left.

    Two ranks run it. vLLM gives a request another random id on each, and a TP forward needs both to
    schedule the same tokens in every step."""
    ranks = []
    for _ in range(2):
        engine = _Engine(
            tmp_path,
            num_blocks=110,
            max_num_seqs=12,
            max_num_batched_tokens=64,
            watermark=0.0,
            async_scheduling=seed % 2 == 0,
        )
        num_resumed_turns = _run_random_sessions(engine, random.Random(seed))
        assert num_resumed_turns > 0
        assert engine.sessions.num_evicted > 0
        assert engine.model.num_preempted > 0

        engine.engine.step()
        assert engine.sessions.num_sessions == 0
        assert engine.scheduler.requests == {}
        assert engine.num_free_blocks == engine.num_free_blocks_at_start
        ranks.append(engine)

    assert ranks[0].model.steps == ranks[1].model.steps


def _run_first_turns(engine: _Engine, num_sessions: int) -> list[list[int]]:
    """Run one turn of sessions s0, s1, ... in order, each in its own group. Returns their histories."""
    histories = []
    for i in range(num_sessions):
        prompt = _tokens(10_000 * i, 50)
        engine.run_turn(f"s{i}", prompt, REPLY, group_id=i)
        histories.append(prompt + REPLY)
    return histories


def test_sessions_idle_longest_make_room_for_waiting_requests(tmp_path) -> None:
    engine = _Engine(tmp_path, max_num_seqs=3)
    histories = _run_first_turns(engine, num_sessions=3)
    # s0 goes idle again, so s1 is idle longest now.
    engine.run_turn("s0", histories[0] + NEW_TOKENS, REPLY)

    engine.run_turn("new", _tokens(90_000, 50), REPLY, group_id=9)

    assert set(engine.sessions._sessions) == {"s0", "s2", "new"}
    assert engine.sessions.num_evicted == 1
    # s1's next turn is a new request, which finds s1's blocks in the prefix cache.
    _, prefill = engine.run_turn("s1", histories[1] + NEW_TOKENS, REPLY)
    assert prefill == [(48, 63)]


def test_idle_sessions_give_up_their_slots_while_a_request_runs(tmp_path) -> None:
    engine = _Engine(tmp_path, max_num_seqs=3)
    _run_first_turns(engine, num_sessions=3)

    for i in range(2):
        engine.add_turn(f"new{i}", _tokens(90_000 + 1000 * i, 5), _tokens(500, 30))
    for _ in range(5):
        engine.engine.step()

    # Both new requests run together: neither waits for the other's slot.
    assert len(engine.scheduler.running) == 2
    assert set(engine.sessions._sessions) == {"s2", "new0", "new1"}


def test_idle_sessions_end_when_free_blocks_run_short(tmp_path) -> None:
    engine = _Engine(tmp_path)
    _run_first_turns(engine, num_sessions=3)

    engine.sessions.free_floor_blocks = engine.num_free_blocks + 1
    engine.sessions.after_step()

    assert set(engine.sessions._sessions) == {"s1", "s2"}


def test_an_ended_session_leaves_only_right_states_in_the_prefix_cache(
    tmp_path,
) -> None:
    """Turn 2 runs from token 58 to 78, over the block boundary at 64. The state it caches there must be the
    one after 64 tokens: turn 3, a new request once the session has ended, starts from it."""
    engine = _Engine(tmp_path)
    [history] = _run_first_turns(engine, num_sessions=1)
    history += _tokens(300, 20)
    _, prefill = engine.run_turn("s0", history, _tokens(400, 1))
    assert prefill == [(58, 64), (64, 78)]
    engine.engine.release_sessions(["s0"], [])

    _, prefill = engine.run_turn("s0", history + _tokens(400, 1) + NEW_TOKENS, REPLY)
    assert prefill == [(64, 80), (80, 84)]


def test_idle_sessions_make_room_for_a_long_prompt_while_a_request_runs(
    tmp_path,
) -> None:
    """vLLM starts the 600-token prompt only when all of it fits, and 5 idle sessions hold the blocks. It
    must not wait for the running request to end."""
    engine = _Engine(tmp_path, num_blocks=150, max_num_batched_tokens=64)
    for i in range(5):
        engine.run_turn(f"s{i}", _tokens(10_000 * i, 250), REPLY, group_id=i)
    running = engine.add_turn("running", _tokens(60_000, 20), _tokens(70_000, 100))
    engine.engine.step()
    assert engine.num_free_blocks < 600 // BLOCK + engine.sessions.free_floor_blocks

    long_prompt = engine.add_turn("long", _tokens(80_000, 600), REPLY)
    finished = []
    while engine.engine.has_unfinished_requests():
        finished += [request.request_id for request in engine.engine.step()]

    assert finished == [long_prompt, running]
    assert 0 < engine.sessions.num_evicted < 5


def test_waiting_turns_that_hold_every_block_do_not_deadlock(tmp_path) -> None:
    """Every session has a turn waiting, so none is idle, and no turn fits. The last one gives its blocks
    back and computes its whole prompt."""
    engine = _Engine(
        tmp_path, num_blocks=36, max_num_batched_tokens=64, max_model_len=400
    )
    histories = _run_first_turns(engine, num_sessions=4)
    assert engine.sessions.num_sessions == 4
    assert engine.num_free_blocks < 260 // BLOCK

    replies = [[*_tokens(500 + i, 3), STOP] for i in range(4)]
    request_ids = [
        engine.add_turn(
            f"s{i}", histories[i] + _tokens(10_000 * i + 5000, 260), replies[i]
        )
        for i in range(4)
    ]
    finished = engine.run()

    assert [finished[request_id].token_ids for request_id in request_ids] == replies


@pytest.mark.parametrize("by_group", [False, True])
def test_release_ends_an_idle_session_now_and_a_running_one_after_its_turn(
    tmp_path, by_group
) -> None:
    engine = _Engine(tmp_path)
    [history] = _run_first_turns(engine, num_sessions=1)
    request_id = engine.add_turn("s0", history + NEW_TOKENS, [*_tokens(300, 5), STOP])
    engine.engine.step()
    release = ([], [0]) if by_group else (["s0"], [])

    # s0 is generating: its turn still ends as usual.
    engine.engine.release_sessions(*release)
    assert engine.sessions.num_sessions == 0
    assert engine.run()[request_id].finish_reason == "stop"
    assert engine.scheduler.requests == {}
    assert engine.num_free_blocks == engine.num_free_blocks_at_start

    # s0 is idle.
    _run_first_turns(engine, num_sessions=1)
    assert engine.num_free_blocks < engine.num_free_blocks_at_start
    engine.engine.release_sessions(*release)
    assert engine.scheduler.requests == {}
    assert engine.num_free_blocks == engine.num_free_blocks_at_start


@pytest.mark.parametrize("change", ["policy_version", "history", "no_new_tokens"])
def test_a_prompt_that_does_not_continue_the_session_starts_a_new_request(
    tmp_path, change
) -> None:
    engine = _Engine(tmp_path)
    [history] = _run_first_turns(engine, num_sessions=1)
    old_request = engine.sessions._sessions["s0"].request
    prompt = {
        "policy_version": history + NEW_TOKENS,
        # E.g. the renderer drops the reply's reasoning from the next prompt.
        "history": PROMPT + REPLY[4:] + NEW_TOKENS,
        "no_new_tokens": history,
    }[change]

    version = 1 if change == "policy_version" else 0
    finished, prefill = engine.run_turn("s0", prompt, REPLY, version=version)

    assert finished.token_ids == REPLY
    # KV of another policy version is never read; the unchanged prompt is still cached.
    assert prefill[0][0] == (0 if change == "policy_version" else 48)
    assert engine.sessions._sessions["s0"].request is not old_request
    assert len(engine.scheduler.requests) == 1


def test_a_second_call_while_the_session_generates_is_an_ordinary_request(
    tmp_path,
) -> None:
    """E.g. an agent that asks for two completions at once. Ending the session would lose the first one."""
    engine = _Engine(tmp_path)
    reply = [*_tokens(100, 30), STOP]
    first = engine.add_turn("s", PROMPT, reply)
    engine.engine.step()
    second = engine.add_turn("s", _tokens(700, 20), REPLY)

    finished = engine.run()

    assert finished[first].token_ids == reply and finished[second].token_ids == REPLY
    assert engine.sessions.num_sessions == 1
    _, prefill = engine.run_turn("s", [*PROMPT, *reply, *NEW_TOKENS], REPLY)
    assert prefill == [(81, 86)]


def test_an_image_prompt_ends_its_idle_session(tmp_path) -> None:
    """Later prompts keep the image, so the session's request would hold its blocks for nothing."""
    engine = _Engine(tmp_path)
    [history] = _run_first_turns(engine, num_sessions=1)
    image_request = EngineRequest(
        request_id="s0/request=2",
        prompt=Prompt(
            token_ids=history + NEW_TOKENS,
            images=(object(),),
            image_placeholders=(PlaceholderRange(offset=60, length=2),),
        ),
        sampling=RequestSampling(stop_token_ids=[], num_topk_logprobs=0, seed=None),
        group_id=0,
        routing_session_id="s0",
        arrival_time=0.0,
    )

    assert not engine.sessions.add_turn(
        image_request, sampling_params=None, priority=0, cache_salt="0"
    )

    assert engine.sessions.num_sessions == 0
    assert engine.num_free_blocks == engine.num_free_blocks_at_start


def test_session_requests_reject_a_second_step_in_flight(tmp_path) -> None:
    """The second step would run a token sampled after the stop token, and the state can't drop it."""
    with pytest.raises(ValueError, match="max_concurrent_batches=3"):
        _Engine(tmp_path, async_scheduling_depth=3)


def test_session_requests_reject_kv_offload() -> None:
    with pytest.raises(ValueError, match="does not support kv_offload"):
        VLLMEngine.Config(
            kv_offload=SimpleCPUKVOffloadConfig(cpu_bytes_per_rank=1 << 30),
            session_kv_holder=VLLMSessionRequests.Config(),
        )
