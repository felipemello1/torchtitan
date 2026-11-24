# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The session KV holder and the SimpleCPU connector inside vLLM's real `Scheduler`, with a fake
model runner."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torchtitan.rl.generator.vllm import simple_cpu_offload
from torchtitan.rl.generator.vllm.session_kv_holder import VLLMSessionKVHolder
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.structured_output import StructuredOutputManager

BLOCK = 16
NUM_GPU_BLOCKS = 48
NUM_CPU_BLOCKS = 32


@pytest.fixture
def scheduler(tmp_path, monkeypatch) -> Scheduler:
    """vLLM's scheduler for a tiny local model: 1 attention + 1 GDN ("align") group, CPU offload."""
    # vLLM rejects a KV connector with expandable segments, which importing torchtitan.rl.train turns on.
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    init_none_hash(sha256)
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "vocab_size": 1024,
        "max_position_embeddings": 4096,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    attention = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    gdn = MambaSpec(
        block_size=BLOCK,
        shapes=((4, 8),),
        dtypes=(torch.float16,),
        page_size_padded=attention.page_size_bytes,
        mamba_cache_mode="align",
    )
    cache_config = CacheConfig(
        block_size=BLOCK,
        cache_dtype="auto",
        enable_prefix_caching=True,
        mamba_cache_mode="align",
    )
    cache_config.num_gpu_blocks = NUM_GPU_BLOCKS
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="float16",
            skip_tokenizer_init=True,
            max_model_len=1024,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=1024,
            is_encoder_decoder=False,
            enable_chunked_prefill=True,
        ),
        cache_config=cache_config,
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_module_path="torchtitan.rl.generator.vllm.simple_cpu_offload",
            kv_connector_extra_config={
                "cpu_bytes_to_use_per_rank": NUM_CPU_BLOCKS * attention.page_size_bytes,
                "lazy_offload": True,
            },
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_GPU_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=NUM_GPU_BLOCKS * attention.page_size_bytes,
                layers=["attn", "gdn"],
                layer_stride=0,
                block_stride=attention.page_size_bytes,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["attn"], attention),
            KVCacheGroupSpec(["gdn"], gdn),
        ],
        prefix_cache_retention_interval=None,
    )
    with patch.object(
        simple_cpu_offload, "get_tp_group", return_value=SimpleNamespace(world_size=1)
    ):
        return Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=BLOCK,
            log_stats=True,
        )


def _step(
    scheduler: Scheduler, holder: VLLMSessionKVHolder, loads_in_flight: set[str]
) -> set[str]:
    """One engine step. The fake model runner samples token 7, finishes this step's CPU stores,
    and finishes the CPU loads of the step before, so loading blocks stay pinned for a step.

    Returns the requests whose CPU load starts this step.
    """
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    new_loads = set(metadata.load_event_to_reqs.get(metadata.load_event, ()))
    completed_stores = {metadata.store_event: 1} if metadata.store_event >= 0 else {}
    req_ids = list(output.num_scheduled_tokens)
    # A request samples once its prompt is computed (schedule() already counted this step).
    sampled = [
        (
            [7]
            if scheduler.requests[req_id].num_computed_tokens
            >= scheduler.requests[req_id].num_prompt_tokens
            else []
        )
        for req_id in req_ids
    ]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: index for index, req_id in enumerate(req_ids)},
            sampled_token_ids=sampled,
            kv_connector_output=KVConnectorOutput(
                finished_recving=loads_in_flight or None,
                kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
                    completed_stores
                ),
            ),
        ),
    )
    holder.after_step()
    return new_loads


def _assert_free_queues_consistent(scheduler: Scheduler) -> None:
    connector = scheduler.connector
    for pool in (
        scheduler.kv_cache_manager.block_pool,
        connector.scheduler_manager.cpu_block_pool,
    ):
        free = pool.free_block_queue.get_all_free_blocks()
        assert len(free) == pool.free_block_queue.num_free_blocks
        assert len({block.block_id for block in free}) == len(free)
        assert all(block.ref_cnt == 0 for block in free)
        # And every unreferenced block is queued.
        assert len(free) == sum(
            not block.is_null and block.ref_cnt == 0 for block in pool.blocks
        )


def test_fresh_prompt_and_full_gpu_hit_count_no_broken_chain(scheduler):
    # vLLM hashes a request's new full blocks before the connector's admission hook runs.
    connector = scheduler.connector
    holder = VLLMSessionKVHolder.Config().build(
        scheduler=scheduler, offload_connector=connector
    )
    block_hasher = get_request_block_hasher(BLOCK, sha256)
    loads_in_flight: set[str] = set()

    def run_turn(request_id: str, prompt: list[int]) -> Request:
        nonlocal loads_in_flight
        request = Request(
            request_id=request_id,
            prompt_token_ids=prompt,
            sampling_params=SamplingParams(max_tokens=4, ignore_eos=True),
            pooling_params=None,
            block_hasher=block_hasher,
        )
        scheduler.add_request(request)
        holder.track(request_id, session_id="s0", group_id=0)
        while request_id in scheduler.requests:
            loads_in_flight = _step(scheduler, holder, loads_in_flight)
        return request

    # Turn 1: a fresh 100-token prompt. Turn 2 continues it; the holder keeps turn 1 on the GPU.
    turn1 = run_turn("s0/turn0", list(range(100, 200)))
    run_turn("s0/turn1", list(turn1.all_token_ids) + list(range(300, 348)))

    assert holder.num_reusable_prefix_tokens > 0 and holder.num_lost_prefix_tokens == 0
    assert connector.broken_chain_requests == {"hole": 0, "no_state": 0}
    assert connector.broken_chain_tokens == {"hole": 0, "no_state": 0}


def test_sessions_cycle_through_holder_evictions_refreshes_and_cpu_loads(scheduler):
    connector = scheduler.connector
    holder = VLLMSessionKVHolder.Config().build(
        scheduler=scheduler, offload_connector=connector
    )
    block_hasher = get_request_block_hasher(BLOCK, sha256)
    num_sessions, num_turns, tool_wait_steps = 6, 8, 3
    # Per session: the last request (None before turn 1), turns done, and the step its next turn is due.
    sessions = {
        f"s{index}": SimpleNamespace(request=None, turns=0, due_step=index)
        for index in range(num_sessions)
    }
    num_cpu_loads = 0
    loads_in_flight: set[str] = set()

    for step in range(2_000):
        for session_id, session in sessions.items():
            in_flight = (
                session.request is not None
                and session.request.request_id in scheduler.requests
            )
            if in_flight or session.turns == num_turns or step < session.due_step:
                continue

            # Turn 1: a unique 40-token prompt. Later turns: the history plus 20 new tool tokens.
            history = [] if session.request is None else session.request.all_token_ids
            new_tokens = [
                100 + 37 * int(session_id[1:]) + 5 * session.turns + offset
                for offset in range(40 if session.request is None else 20)
            ]
            session.request = Request(
                request_id=f"{session_id}/turn{session.turns}",
                prompt_token_ids=list(history) + new_tokens,
                sampling_params=SamplingParams(max_tokens=4, ignore_eos=True),
                pooling_params=None,
                block_hasher=block_hasher,
            )
            scheduler.add_request(session.request)
            holder.track(session.request.request_id, session_id=session_id, group_id=0)
            session.turns += 1

        loads_in_flight = _step(scheduler, holder, loads_in_flight)
        num_cpu_loads += len(loads_in_flight)
        _assert_free_queues_consistent(scheduler)

        for session in sessions.values():
            just_finished = (
                session.request is not None
                and session.request.request_id not in scheduler.requests
                and session.due_step <= step
            )
            if just_finished:
                session.due_step = step + tool_wait_steps

        if all(session.turns == num_turns for session in sessions.values()) and not (
            scheduler.has_requests()
        ):
            break
    else:
        pytest.fail(f"sessions did not finish: {sessions}")

    assert holder.num_evicted > 0
    assert connector.num_refreshed_blocks > 0
    assert connector.num_demoted_blocks > 0
    assert connector.num_stored_blocks > 0
    assert num_cpu_loads > 0
    assert sum(connector.gpu_evicted_blocks.values()) > 0
    assert 0 < holder.num_reusable_prefix_tokens
    assert 0 <= holder.num_lost_prefix_tokens <= holder.num_reusable_prefix_tokens

    # The rollouts end: every hold goes back to vLLM, and the release hints drain.
    holder.release(group_ids=[0])
    for _ in range(10):
        if not holder.has_pending_work:
            break
        loads_in_flight = _step(scheduler, holder, loads_in_flight)
    assert not holder.has_pending_work
    assert holder.num_sessions == 0 and holder.num_held_blocks == 0
    _assert_free_queues_consistent(scheduler)
