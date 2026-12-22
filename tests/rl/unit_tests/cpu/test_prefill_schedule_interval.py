# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`VLLMEngine.Config.prefill_schedule_interval` on vLLM's real engine core and async scheduler,
with no model: which steps two DP ranks prefill on."""

import queue
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from torchtitan.rl.generator.types import EngineRequest, RequestSampling
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan.rl.rollout.types import Prompt
from vllm.config import DeviceConfig, SchedulerConfig, VllmConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

MAX_NUM_BATCHED_TOKENS = 32


class _FakeExecutor:
    """Samples one token for each request whose prompt is done; records each step's prefill tokens."""

    def __init__(self, scheduler: AsyncScheduler):
        self._scheduler = scheduler
        self.prefill_tokens = 0

    def execute_model(self, scheduler_output, non_block):
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        self.prefill_tokens = sum(
            num_tokens for num_tokens in num_scheduled_tokens.values() if num_tokens > 1
        )
        self._output = ModelRunnerOutput(
            req_ids=list(num_scheduled_tokens),
            sampled_token_ids=[
                [] if self._scheduler.requests[request_id].is_prefill_chunk else [7]
                for request_id in num_scheduled_tokens
            ],
        )
        return Future()

    def sample_tokens(self, grammar_output, non_block):
        output: Future[ModelRunnerOutput] = Future()
        output.set_result(self._output)
        return output


def _engine_core(prefill_schedule_interval: int) -> EngineCore:
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    # The model attributes vLLM 0.35's scheduler reads.
    config.model_config = SimpleNamespace(
        max_model_len=1024,
        runner_type="generate",
        is_diffusion=False,
        is_encoder_decoder=False,
        uses_mrope=False,
        supports_multimodal_inputs=False,
        multimodal_config=None,
        return_sampling_mask=False,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=1024,
        max_num_seqs=8,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        prefill_schedule_interval=prefill_schedule_interval,
        is_encoder_decoder=False,
        async_scheduling=True,
    )
    config.cache_config.num_gpu_blocks = 100
    config.cache_config.enable_prefix_caching = False
    attention = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    )
    engine_core = EngineCore.__new__(EngineCore)
    engine_core.vllm_config = config
    engine_core.collect_stats = False
    engine_core.scheduler = AsyncScheduler(
        config,
        KVCacheConfig(
            num_blocks=100,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroup.from_layers({"attention": attention})],
        ),
        structured_output_manager=Mock(),
        block_size=16,
    )
    engine_core.model_executor = _FakeExecutor(engine_core.scheduler)
    engine_core.batch_queue = deque(maxlen=2)
    engine_core.batch_queue_size = 2
    engine_core.deferred_step = None
    engine_core.is_mm_encoder_only = False
    engine_core.is_pooling_model = False
    engine_core._pp_admission = False
    engine_core.aborts_queue = queue.Queue()
    engine_core._weight_version = "default"
    engine_core.prefill_schedule_interval = prefill_schedule_interval
    engine_core.num_executed_steps = 0
    return engine_core


class _FakeLLMEngine:
    """vLLM's `LLMEngine` around a real `EngineCore`."""

    def __init__(self, engine_core: EngineCore):
        self.engine_core = SimpleNamespace(engine_core=engine_core)
        self.renderer = SimpleNamespace(render_cmpl=lambda prompts: prompts)

    def add_request(self, *, request_id, prompt, params, arrival_time, priority):
        self.engine_core.engine_core.scheduler.add_request(
            Request(
                request_id=request_id,
                prompt_token_ids=prompt["prompt_token_ids"],
                sampling_params=params,
                pooling_params=None,
                arrival_time=arrival_time,
                priority=priority,
            )
        )
        return request_id

    def step(self):
        self.engine_core.engine_core.step_with_batch_queue()
        return []


def _dp_rank_engine(prefill_schedule_interval: int) -> VLLMEngine:
    """One DP rank's `VLLMEngine` (no engine build)."""
    engine = VLLMEngine.__new__(VLLMEngine)
    engine.config = VLLMEngine.Config(
        prefill_schedule_interval=prefill_schedule_interval
    )
    engine._engine = _FakeLLMEngine(_engine_core(prefill_schedule_interval))
    engine._coordinate_kv_offload = False
    engine._reset_kv_cache_on_model_state_dict_load = True
    engine._session_kv_holder = None
    return engine


def _request(request_id: str, num_prompt_tokens: int) -> EngineRequest:
    return EngineRequest(
        request_id=request_id,
        prompt=Prompt(token_ids=[1] * num_prompt_tokens),
        sampling=RequestSampling(
            max_tokens=500, stop_token_ids=[], num_topk_logprobs=0, seed=None
        ),
        group_id=0,
        routing_session_id=request_id,
        arrival_time=0.0,
    )


@pytest.mark.parametrize(
    "prefill_schedule_interval, expected_prefill_tokens_by_step",
    [
        # Every rank drains its own backlog as fast as it can.
        (1, [{0: 32, 1: 8, 6: 31, 7: 31, 8: 30, 9: 8}, {6: 28, 12: 30, 13: 20}]),
        # From step 6 on, both ranks prefill only on every 4th step after a decision: 6, 10,
        # then 12, 16. Rank 0 leaves "c" waiting at step 6, and rank 1 is idle until then;
        # neither moves its next prefill step. On step 1 rank 0 has nothing decoding yet, so it
        # prefills.
        (4, [{0: 32, 1: 8, 6: 31, 10: 31, 12: 30, 16: 8}, {6: 28, 12: 30, 16: 20}]),
    ],
)
def test_dp_ranks_prefill_on_the_same_steps(
    prefill_schedule_interval, expected_prefill_tokens_by_step
):
    # Step of each engine loop decision -> the requests it admits on rank 0 and on rank 1.
    decisions = {
        0: ([_request("a", 40)], []),
        6: (
            [_request("b", 60), _request("c", 40)],
            [_request("d", 8), _request("e", 20)],
        ),
        12: ([], [_request("f", 50)]),
    }
    engines = [_dp_rank_engine(prefill_schedule_interval) for _ in range(2)]
    prefill_tokens_by_step: list[dict[int, int]] = [{}, {}]
    for step in range(18):
        for rank, engine in enumerate(engines):
            if step in decisions:
                assert engine.add_requests(decisions[step][rank]) == []

            executor = engine._engine.engine_core.engine_core.model_executor
            executor.prefill_tokens = 0
            engine.step()
            if executor.prefill_tokens:
                prefill_tokens_by_step[rank][step] = executor.prefill_tokens
    assert prefill_tokens_by_step == expected_prefill_tokens_by_step
