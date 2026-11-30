# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Session release must preserve shared prefixes and pending transfer sources; the CPU KV
counters must see what the CPU cache holds."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torchtitan.rl.generator.vllm import simple_cpu_offload_connector
from torchtitan.rl.generator.vllm.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.metrics.stats import PrefillStats
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata


@pytest.mark.parametrize("finished_hashes", [(b"a", b"z"), (b"z", b"a")])
def test_cpu_eviction_preserves_active_hashes_and_rank_independent_order(
    finished_hashes,
):
    pool = BlockPool(7, True, 16)
    (
        active_primary,
        active_secondary,
        finished,
        duplicate,
        other,
        pinned,
    ) = pool.get_new_blocks(6)
    first_hash, second_hash = finished_hashes
    for block, hashes in (
        (active_primary, [b"active-primary", b"released-alias"]),
        (active_secondary, [b"released-primary", b"active-alias"]),
        (finished, [first_hash]),
        (duplicate, [first_hash]),
        (other, [second_hash]),
        (pinned, [b"pinned"]),
    ):
        for block_hash in hashes:
            pool._insert_block_hash(
                make_block_hash_with_group_id(block_hash, 0), block, num_tokens=16
            )
    pool.free_blocks([active_primary, active_secondary, finished, duplicate, other])
    connector = SimpleCPUOffloadConnector.__new__(SimpleCPUOffloadConnector)
    connector.scheduler_manager = SimpleNamespace(
        cpu_block_pool=pool, group_block_sizes=[16]
    )
    connector.release_session_cache(
        {b"released-alias", b"released-primary", first_hash, second_hash, b"pinned"},
        {b"active-primary", b"active-alias"},
    )
    # Hash order can differ across TP ranks. Physical eviction order must not.
    # Demotion preserves cached data; allocation actually reclaims it later.
    assert pool.get_cached_block(first_hash, [0]) == [finished]
    assert pool.get_new_blocks(5) == [
        finished,
        duplicate,
        other,
        active_primary,
        active_secondary,
    ]
    assert pinned.ref_cnt == 1


def test_cpu_save_snapshot_includes_unsubmitted_tail():
    connector = SimpleCPUOffloadConnector.__new__(SimpleCPUOffloadConnector)
    manager = SimpleNamespace(
        _store_event_to_blocks={3: object()},
        _abandoned_store_event_to_blocks={2: object()},
        _pending_finished_stores=[object()],
        _store_event_counter=4,
    )
    connector.scheduler_manager = manager
    pending = connector.get_pending_save_ids()
    assert pending == {2, 3, 4}
    manager._pending_finished_stores.clear()
    manager._store_event_to_blocks[4] = object()
    manager._store_event_counter = 5
    assert connector.get_pending_save_ids() == pending
    manager._abandoned_store_event_to_blocks.clear()
    manager._store_event_to_blocks = {5: object()}
    assert not pending & connector.get_pending_save_ids()


def _connector(cpu_pool: BlockPool, **manager_fields) -> SimpleCPUOffloadConnector:
    """Our connector over a real CPU pool; vLLM's manager is a stub with `manager_fields`."""
    manager = SimpleNamespace(
        cpu_block_pool=cpu_pool,
        bind_gpu_block_pool=lambda pool: None,
        update_state_after_alloc=lambda *args: None,
        request_finished_all_groups=lambda *args: (False, None),
        **manager_fields,
    )

    def init(connector, *_):
        connector.scheduler_manager = manager

    with (
        patch.object(
            simple_cpu_offload_connector.VllmSimpleCPUOffloadConnector,
            "__init__",
            new=init,
        ),
        patch.object(
            simple_cpu_offload_connector,
            "get_tp_group",
            return_value=SimpleNamespace(world_size=1),
        ),
    ):
        return SimpleCPUOffloadConnector(Mock(), Mock(), Mock())


def _cache(pool: BlockPool, block_hashes: list[bytes], group_id: int = 0) -> None:
    """Put one block per hash into `pool`'s prefix cache, then free them (cached, evictable)."""
    blocks = pool.get_new_blocks(len(block_hashes))
    for block, block_hash in zip(blocks, block_hashes):
        pool._insert_block_hash(
            make_block_hash_with_group_id(block_hash, group_id), block, num_tokens=16
        )
    pool.free_blocks(blocks)


def test_gpu_block_reuse_counts_hashed_blocks_by_cpu_copy():
    cpu_pool = BlockPool(4, True, 16)
    _cache(cpu_pool, [b"copied"])
    gpu_pool = BlockPool(5, True, 16)
    _cache(gpu_pool, [b"copied", b"uncopied"])
    connector = _connector(cpu_pool)
    connector.bind_gpu_block_pool(gpu_pool)

    # All 4 free GPU blocks: 2 hashed, 2 that never held a hash.
    gpu_pool.get_new_blocks(4)

    assert connector.num_reused_gpu_blocks == {
        "with_cpu_copy": 1,
        "without_cpu_copy": 1,
    }


def test_gpu_block_reuse_counter_refuses_vllm_kv_cache_metrics():
    gpu_pool = BlockPool(5, True, 16, metrics_collector=KVCacheMetricsCollector())
    with pytest.raises(ValueError, match="kv_cache_metrics"):
        _connector(BlockPool(4, True, 16)).bind_gpu_block_pool(gpu_pool)


def _prompt(request_id: str, block_hashes: list[bytes], num_cached_tokens: int):
    """A prompt of 6 full 16-token blocks plus 1 token, as the connector sees it."""
    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=16 * 6 + 1,
        num_local_cached_tokens=num_cached_tokens,
        num_external_cached_tokens=0,
    )
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=16 * 6 + 1,
        block_hashes=block_hashes,
        prefill_stats=prefill_stats,
    )


@pytest.mark.parametrize("hash_block_size", [16, 8])
def test_broken_chain_counts_a_hole_and_a_missing_gdn_state(hash_block_size):
    # Attention blocks h0..h5; the hit covers h0, h1 (32 tokens). Hashes at 8 tokens: two per block.
    def hashes(name: str) -> list[bytes]:
        per_block = 16 // hash_block_size
        return [
            f"{name}{index}-{part}".encode()
            for index in range(6)
            for part in range(per_block)
        ]

    def block_hash(name: str, index: int) -> bytes:
        return hashes(name)[(index + 1) * (16 // hash_block_size) - 1]

    cpu_pool = BlockPool(12, True, 16)
    gpu_pool = BlockPool(4, True, 16)
    # "hole": h2 is gone, h3 and h4 are on the CPU. "no_state": h2 and h3 are on the CPU.
    _cache(cpu_pool, [block_hash("hole", 3), block_hash("hole", 4)])
    _cache(cpu_pool, [block_hash("state", 2), block_hash("state", 3)])
    # "gpu": h2 is in another request's GPU block, h3 on the CPU: the hit stopped on h2's GDN state.
    # "own": h2 is only in this request's new GPU block (vLLM hashes it before the connector sees it).
    _cache(cpu_pool, [block_hash("gpu", 3), block_hash("own", 3)])
    _cache(gpu_pool, [block_hash("gpu", 2)])
    (own_block,) = gpu_pool.get_new_blocks(1)
    gpu_pool._insert_block_hash(
        make_block_hash_with_group_id(block_hash("own", 2), 0), own_block, num_tokens=16
    )
    connector = _connector(
        cpu_pool, fa_block_size=16, hash_block_size=hash_block_size, fa_gidx=0
    )
    connector.bind_gpu_block_pool(gpu_pool)

    for name, own_blocks in (
        ("hole", []),
        ("state", []),
        ("tail", []),
        ("gpu", []),
        ("own", [own_block]),
    ):
        request = _prompt(name, hashes(name), 32)
        blocks = SimpleNamespace(blocks=(own_blocks,))
        connector.update_state_after_alloc(request, blocks, 0)
        # vLLM's second call, once a CPU load finishes, counts nothing.
        connector.update_state_after_alloc(request, blocks, 0)

    assert connector.num_broken_chain_requests == {"hole": 2, "no_state": 1}
    # hole: h2..h4 (3 blocks) and own's h2..h3 (2 blocks); no_state: h2..h3 (2 blocks).
    assert connector.num_broken_chain_tokens == {"hole": 80, "no_state": 32}


def _lazy_cpu_offload(num_gpu_blocks: int, num_cpu_blocks: int):
    """Our connector over vLLM's real lazy CPU offload manager and a real GPU pool: one attention
    KV group of 16-token blocks."""
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_gpu_blocks * spec.page_size_bytes,
                layers=["attn"],
                layer_stride=0,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(["attn"], spec)],
    )
    vllm_config = SimpleNamespace(
        kv_events_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, world_size=1),
        model_config=SimpleNamespace(max_model_len=256),
        max_in_flight_tokens=None,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
    )
    manager = SimpleCPUOffloadScheduler(
        vllm_config,
        kv_cache_config,
        cpu_capacity_bytes=num_cpu_blocks * spec.page_size_bytes,
        scheduler_block_size=16,
        hash_block_size=16,
        lazy_offload=True,
    )

    def init(connector, *_):
        connector.scheduler_manager = manager

    with (
        patch.object(
            simple_cpu_offload_connector.VllmSimpleCPUOffloadConnector,
            "__init__",
            new=init,
        ),
        patch.object(
            simple_cpu_offload_connector,
            "get_tp_group",
            return_value=SimpleNamespace(world_size=1),
        ),
    ):
        connector = SimpleCPUOffloadConnector(Mock(), Mock(), Mock())
    gpu_pool = BlockPool(num_gpu_blocks, True, 16)
    connector.bind_gpu_block_pool(gpu_pool)
    return connector, gpu_pool


def _request(request_id: str, num_tokens: int) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def _step_output() -> SimpleNamespace:
    """The scheduler output fields vLLM's lazy `build_connector_meta` reads."""
    return SimpleNamespace(preempted_req_ids=set())


def _copy_and_finish(connector) -> None:
    """One scheduler step of vLLM's lazy walk, then its copy finishes."""
    store = connector.build_connector_meta(_step_output())
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
                {store.store_event: 1}
            )
        )
    )


def _fill_free_queue_with_hashed_blocks(gpu_pool, num_blocks: int) -> list:
    """`num_blocks` hashed GPU blocks of one finished request, in the free queue in order."""
    finished = _request("finished", num_blocks * 16 + 1)
    gpu_blocks = gpu_pool.get_new_blocks(num_blocks)
    for gpu_block, block_hash in zip(gpu_blocks, finished.block_hashes):
        gpu_pool._insert_block_hash(
            make_block_hash_with_group_id(block_hash, 0), gpu_block, num_tokens=16
        )
    gpu_pool.free_blocks(gpu_blocks)
    return gpu_blocks


def test_a_finished_lazy_copy_leaves_its_gpu_blocks_first_to_reuse():
    init_none_hash(sha256)
    # The CPU holds 3 blocks (plus vLLM's null block), fewer than the 11 hashed blocks in the
    # GPU free queue.
    connector, gpu_pool = _lazy_cpu_offload(num_gpu_blocks=12, num_cpu_blocks=4)
    _fill_free_queue_with_hashed_blocks(gpu_pool, 11)
    _copy_and_finish(connector)  # copies blocks 1-3

    gpu_pool.get_new_blocks(3)

    # vLLM frees a finished copy's GPU blocks to the free queue's tail, so it would reuse
    # blocks 4-6, which have no CPU copy.
    assert connector.num_reused_gpu_blocks == {
        "with_cpu_copy": 3,
        "without_cpu_copy": 0,
    }


def test_the_lazy_walk_starts_at_the_free_queue_head():
    init_none_hash(sha256)
    # vLLM's walk covers 8 blocks per step (`_target_free`).
    connector, gpu_pool = _lazy_cpu_offload(num_gpu_blocks=12, num_cpu_blocks=16)
    gpu_blocks = _fill_free_queue_with_hashed_blocks(gpu_pool, 11)
    _copy_and_finish(connector)  # copies blocks 1-8
    # The CPU drops block 1's copy (its LRU, or a session release hint).
    cpu_pool = connector.scheduler_manager.cpu_block_pool
    first_copy = cpu_pool.cached_block_hash_to_block.get_one_block(
        gpu_blocks[0].block_hash
    )
    cpu_pool.evict_blocks({first_copy.block_id})

    _copy_and_finish(connector)
    gpu_pool.get_new_blocks(4)

    # vLLM's walk resumes after block 8: it would copy blocks 9-11, never block 1 again.
    assert connector.num_reused_gpu_blocks == {
        "with_cpu_copy": 4,
        "without_cpu_copy": 0,
    }


def test_store_and_load_counts_follow_vllms_lazy_offload():
    init_none_hash(sha256)
    connector, gpu_pool = _lazy_cpu_offload(num_gpu_blocks=8, num_cpu_blocks=4)
    # A finished request's 2 full blocks (tokens 0-31), hashed, in the GPU free queue.
    _fill_free_queue_with_hashed_blocks(gpu_pool, 2)

    # The lazy walk copies both to the CPU; the store completes.
    _copy_and_finish(connector)

    # vLLM reuses every free GPU block for new KV, the 2 copied ones included.
    gpu_pool.free_blocks(gpu_pool.get_new_blocks(gpu_pool.get_num_free_blocks()))
    # A prompt with the same 32-token prefix loads them from the CPU.
    second = _request("second", 40)
    num_cpu_hit_tokens, _ = connector.get_num_new_matched_tokens(second, 0)
    # As vLLM's scheduler does before the allocation.
    second.prefill_stats.set(
        num_prompt_tokens=40,
        num_local_cached_tokens=0,
        num_external_cached_tokens=num_cpu_hit_tokens,
    )
    connector.update_state_after_alloc(
        second, KVCacheBlocks((gpu_pool.get_new_blocks(3),)), num_cpu_hit_tokens
    )
    connector.build_connector_meta(_step_output())

    assert (connector.num_stored_blocks, connector.num_loaded_blocks) == (2, 2)
    assert connector.num_loaded_tokens == 32
    assert connector.num_reused_gpu_blocks == {
        "with_cpu_copy": 2,
        "without_cpu_copy": 0,
    }
    # A CPU hit is not a broken chain.
    assert connector.num_broken_chain_requests == {"hole": 0, "no_state": 0}
