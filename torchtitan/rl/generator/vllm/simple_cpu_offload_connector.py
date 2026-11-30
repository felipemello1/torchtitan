# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adapt local CPU offload to Titan's TP groups and session release hints, and count
what the CPU cache does."""

from typing import Any

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector as VllmSimpleCPUOffloadConnector,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_block_hash,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata


class SimpleCPUOffloadConnector(VllmSimpleCPUOffloadConnector):
    """Local CPU caches with a save-completion quorum scoped to one TP group.

    Every scheduler queries its own CPU cache. Coordinated store completions and
    block release keep those caches consistent; no leader lookup is needed.

    In lazy mode, each step copies the hashed GPU blocks at the head of vLLM's free queue, the
    ones vLLM reuses next, and a finished copy leaves its GPU blocks at the head
    (`build_connector_meta`, `update_connector_output`).

    The scheduler side also counts what the CPU cache does since the engine started, in plain
    ints and dicts of ints that `VLLMEngine.log_stats` reads from another thread:

        num_stored_blocks, num_loaded_blocks      blocks copied to / from the CPU, all KV groups
        num_reused_gpu_blocks[with_cpu_copy|without_cpu_copy]
                                                  hashed GPU blocks vLLM reused for new KV, all KV groups
        num_broken_chain_requests[hole|no_state]  prompts whose prefix hit stopped before attention blocks
                                                  the CPU holds (`_count_broken_chain`)
        num_broken_chain_tokens[hole|no_state]    their tokens, from the hit's end to the last CPU block
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        if self.scheduler_manager is not None:
            # external_launcher world_size includes independent DP replicas.
            # TODO(acisseJZhong): vLLM has no TP-scoped save quorum, so this sets the
            # private _expected_worker_count: https://github.com/vllm-project/vllm/issues/69786
            self.scheduler_manager._expected_worker_count = get_tp_group().world_size
        # Prompt tokens this connector loaded from CPU into admitted requests (scheduler side).
        self.num_loaded_tokens = 0
        self.num_stored_blocks = 0
        self.num_loaded_blocks = 0
        self.num_reused_gpu_blocks = {"with_cpu_copy": 0, "without_cpu_copy": 0}
        self.num_broken_chain_requests = {"hole": 0, "no_state": 0}
        self.num_broken_chain_tokens = {"hole": 0, "no_state": 0}
        # Requests already checked for a broken chain, until vLLM finishes them.
        self._admitted_request_ids: set[str] = set()
        self._gpu_block_pool: BlockPool | None = None

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        """Count GPU block reuse through the pool's `metrics_collector` hook."""
        super().bind_gpu_block_pool(gpu_block_pool)
        if gpu_block_pool.metrics_collector is not None:
            raise ValueError(
                "SimpleCPUOffloadConnector counts GPU block reuse through the GPU block "
                "pool's metrics_collector, which vLLM's kv_cache_metrics already uses: turn "
                "ObservabilityConfig.kv_cache_metrics off"
            )

        self._gpu_block_pool = gpu_block_pool
        # TODO: drop this collector once vLLM's SimpleCPU metrics (vllm-project/vllm#57251)
        # count GPU blocks reused without a CPU copy.
        gpu_block_pool.metrics_collector = _GPUBlockReuseCounter(
            cpu_block_pool=self.scheduler_manager.cpu_block_pool,
            counts=self.num_reused_gpu_blocks,
        )

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        """Count the prompt tokens loaded from CPU; at admission, count a broken prefix chain."""
        self.num_loaded_tokens += num_external_tokens
        super().update_state_after_alloc(request, blocks, num_external_tokens)

        # vLLM calls this again once a CPU load finishes; only the first call admits. The
        # prefill stats are gone once the prompt is prefilled (a re-admission after preemption).
        stats = request.prefill_stats
        if stats is None or request.request_id in self._admitted_request_ids:
            return

        self._admitted_request_ids.add(request.request_id)
        self._count_broken_chain(request, blocks, stats.num_cached_tokens)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        # vLLM calls this for a connector that supports the hybrid allocator, as this one does.
        self._admitted_request_ids.discard(request.request_id)
        return super().request_finished_all_groups(request, block_ids)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> SimpleCPUOffloadMetadata:
        """Start vLLM's lazy walk at the free queue's head, then count this step's CPU stores and
        loads."""
        # TODO: drop once the vLLM pin includes vllm-project/vllm#65237. vLLM resumes the walk after
        # a cursor, so it skips a head block whose CPU copy was dropped since the last walk.
        self.scheduler_manager._cursor = None
        metadata = super().build_connector_meta(scheduler_output)
        self.num_stored_blocks += len(metadata.store_cpu_blocks)
        self.num_loaded_blocks += len(metadata.load_cpu_blocks)
        return metadata

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Process finished copies, then put the GPU blocks of finished lazy stores back at the
        head of the free queue, where vLLM reuses blocks first:

            free queue before the copy of A, B:  A B C D
            vLLM frees A, B after the copy:      C D A B   (vLLM reuses C, D first: no CPU copy)
            then here:                           A B C D
        """
        manager = self.scheduler_manager
        storing = dict(manager._store_event_to_blocks)
        super().update_connector_output(connector_output)
        if not manager._lazy_mode:
            return

        # TODO: drop once the vLLM pin includes vllm-project/vllm#59383 (`free_blocks(evict_first=...)`).
        finished = [
            self._gpu_block_pool.blocks[block_id]
            for store_event, transfer in storing.items()
            if store_event not in manager._store_event_to_blocks
            for block_id in transfer.gpu_block_ids
        ]
        # The ones back in the free queue with their hash; vLLM already put unhashed ones first.
        stored = [
            block
            for block in finished
            if block.ref_cnt == 0 and block.block_hash is not None
        ]
        free_block_queue = self._gpu_block_pool.free_block_queue
        for block in stored:
            free_block_queue.remove(block)
        free_block_queue.prepend_n(stored)

    def get_pending_save_ids(self) -> set[int]:
        """Snapshot queued/in-flight saves, including the next finish-time batch."""
        manager = self.scheduler_manager
        assert manager is not None
        # TODO(acisseJZhong): reads the manager's private save state. Upstream
        # session eviction hints that apply after pending saves would replace it:
        # https://github.com/vllm-project/vllm/issues/51428
        pending = set(manager._store_event_to_blocks) | set(
            manager._abandoned_store_event_to_blocks
        )
        if manager._pending_finished_stores:
            # build_connector_meta folds these tails into the next store event.
            pending.add(manager._store_event_counter)
        return pending

    def release_session_cache(
        self, block_hashes: set[BlockHash], active_hashes: set[BlockHash]
    ) -> None:
        """Make unused CPU blocks the next evicted, preserving their cached data."""
        manager = self.scheduler_manager
        assert manager is not None
        pool = manager.cpu_block_pool
        blocks = {}
        for block_hash in block_hashes:
            for group_id in range(len(manager.group_block_sizes)):
                cached = pool.cached_block_hash_to_block._cache.get(
                    make_block_hash_with_group_id(block_hash, group_id)
                )
                if cached is None:
                    continue
                # Simultaneous saves may cache several physical copies of a hash.
                for block in cached.values() if isinstance(cached, dict) else [cached]:
                    aliases = [
                        block.block_hash,
                        *pool.cached_block_hashes_by_block.get(block.block_id, ()),
                    ]
                    if block.ref_cnt == 0 and not any(
                        get_block_hash(alias) in active_hashes for alias in aliases
                    ):
                        blocks[block.block_id] = block
        # TODO(acisseJZhong): replace direct cache-index and free-queue access
        # with upstream session eviction hints that protect active aliases:
        # https://github.com/vllm-project/vllm/issues/51428
        # Block IDs agree across TP ranks; hashes may use per-process seeds.
        ordered_blocks = [blocks[block_id] for block_id in sorted(blocks)]
        for block in ordered_blocks:
            pool.free_block_queue.remove(block)
        pool.free_block_queue.prepend_n(ordered_blocks)

    def _count_broken_chain(
        self, request: Request, blocks: KVCacheBlocks, num_cached_tokens: int
    ) -> None:
        """Count a prompt whose prefix hit stopped before attention blocks the CPU still holds.

        The prompt's attention blocks past the hit: `c` on the CPU, `g` on the GPU in another
        request's block, `x` on neither:

            hit | c c c x   -> "no_state": the next block is on the CPU, so its GDN state was gone
            hit | x c c x   -> "hole": the next block is gone, later ones are on the CPU
            hit | g c c x   -> not counted: the next block is still on the GPU
            hit | x x x x   -> not counted: the session's tail is gone

        Tokens: from the hit's end to the end of the last CPU block (3 blocks in both counted cases).
        This request's own blocks (`blocks`) are not "on the GPU": `allocate_slots` already hashed them.
        """
        manager = self.scheduler_manager
        block_size = manager.fa_block_size
        hashes_per_block = block_size // manager.hash_block_size
        # A hit never covers the prompt's last token.
        num_hittable_blocks = (request.num_prompt_tokens - 1) // block_size
        block_hashes = [
            make_block_hash_with_group_id(
                request.block_hashes[(index + 1) * hashes_per_block - 1],
                manager.fa_gidx,
            )
            for index in range(num_cached_tokens // block_size, num_hittable_blocks)
        ]
        on_cpu = [
            manager.cpu_block_pool.cached_block_hash_to_block.get_one_block(block_hash)
            is not None
            for block_hash in block_hashes
        ]
        if not any(on_cpu):
            return

        if not on_cpu[0]:
            # A GPU copy outside this request: the hit stopped on its GDN state, no block was lost.
            own_block_ids = {block.block_id for block in blocks.blocks[manager.fa_gidx]}
            # TODO: reads the pool's private cache index, as `release_session_cache` does:
            # https://github.com/vllm-project/vllm/issues/51428
            cached = self._gpu_block_pool.cached_block_hash_to_block._cache.get(
                block_hashes[0], {}
            )
            gpu_copies = cached.values() if isinstance(cached, dict) else [cached]
            if any(copy.block_id not in own_block_ids for copy in gpu_copies):
                return

        cause = "no_state" if on_cpu[0] else "hole"
        num_lost_blocks = len(on_cpu) - on_cpu[::-1].index(True)
        self.num_broken_chain_requests[cause] += 1
        self.num_broken_chain_tokens[cause] += num_lost_blocks * block_size


class _GPUBlockReuseCounter(KVCacheMetricsCollector):
    """Count hashed GPU blocks the allocator reuses, by whether the CPU cache holds a copy.

    vLLM's `BlockPool` calls `on_block_evicted` on each block it hands out, before it drops the
    block's hash; `VLLMSessionKVEvictor._evict` detaches this around its own drops. The sampling
    hooks that feed vLLM's own block-lifetime metrics do nothing here.

    Example:

        counts = {"with_cpu_copy": 0, "without_cpu_copy": 0}
        gpu_pool.metrics_collector = _GPUBlockReuseCounter(cpu_block_pool=cpu_pool, counts=counts)
        gpu_pool.get_new_blocks(2)  # reuses a hashed block with a CPU copy and an unhashed one
        # counts -> {"with_cpu_copy": 1, "without_cpu_copy": 0}
    """

    def __init__(self, *, cpu_block_pool: BlockPool, counts: dict[str, int]) -> None:
        super().__init__()
        self._cpu_block_pool = cpu_block_pool
        self._counts = counts

    def on_block_allocated(self, block: KVCacheBlock) -> None:
        pass

    def on_block_accessed(self, block: KVCacheBlock) -> None:
        pass

    def on_block_evicted(self, block: KVCacheBlock) -> None:
        if block.block_hash is None:
            return

        cpu_copy = self._cpu_block_pool.cached_block_hash_to_block.get_one_block(
            block.block_hash
        )
        self._counts["without_cpu_copy" if cpu_copy is None else "with_cpu_copy"] += 1
