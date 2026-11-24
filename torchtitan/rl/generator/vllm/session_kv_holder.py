# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hold each multi-turn session's reusable KV between its turns."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, NamedTuple

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.request import Request, RequestStatus

from torchtitan.config import Configurable


class VLLMSessionKVHolder(Configurable):
    """Keeps each multi-turn session's cached prefix on GPU between its turns.

    With a CPU offload connector, session/group release also sends eviction hints
    after outstanding saves finish, protecting hashes used by other local sessions.

    Between turns (a tool call, an env step) a session has no request in vLLM, so its blocks sit in
    vLLM's free queue, where any new request can take them; the next turn then recomputes its
    history. The holder takes a reference on them instead:

        turn 1 prefill done  ->  hold the blocks turn 2 would hit (attention + Gated-DeltaNet state)
        tool call            ->  held: no other request can take them
        turn 2 prefill done  ->  hold the blocks turn 3 would hit, drop turn 1's hold
        rollout ends         ->  release: the blocks go back to vLLM's free queue, still cached

    It holds at prefill, not at the turn's end: in vLLM's hybrid "align" mode the prompt-end GDN
    state leaves the request when decode starts.

    When memory runs short, it releases whole idle sessions, idle longest first:
    - after each step, while fewer than ``floor`` blocks are free: the next step needs room, and the
      holder can't act inside a step;
    - after a step where nothing runs and requests wait for blocks, excluding pending KV loads.

    The floor is vLLM's watermark plus the most blocks the next step can add to running requests
    (vLLM schedules them before it admits new ones):

        free_floor_blocks = watermark_blocks
            + per KV cache group: cdiv(max_num_scheduled_tokens, block_size)  # one prefill chunk
        floor = free_floor_blocks
            + num_kv_cache_groups x len(running)  # a block each at a block boundary

    - Held blocks count as used in vLLM's ``kv_cache_usage``.
    - Every mutating method runs on every rank's engine thread in the same order, so the TP ranks'
      schedulers stay identical.

    Example:

        holder = VLLMSessionKVHolder.Config().build(scheduler=scheduler)
        internal_id = engine.add_request(request_id="group=3/rollout=0/turn=2", ...)
        holder.track(internal_id, session_id="group=3/rollout=0", group_id=3)
        engine.step()
        holder.after_step()  # holds new prefixes, then releases idle sessions for the next step
        holder.release(session_ids=["group=3/rollout=0"])  # the rollout ended

    Args:
        scheduler: The vLLM v1 scheduler of this rank's in-process engine.
        offload_connector: Optional connector with ``get_pending_save_ids()``,
            ``release_session_cache(released_hashes, active_hashes)``,
            ``refresh_session_cache(blocks)``, ``demote_session_cache(hashes, active_hashes)``
            and ``pop_cached_tokens(request_id)``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        scheduler: Any,
        offload_connector: Any | None = None,
    ) -> None:
        del config
        # Partial-block prefix hits move the replay point away from the prompt-end block this holds.
        if scheduler.kv_cache_manager.coordinator.enable_partial_hash_hits:
            raise ValueError(
                "session_kv_holder does not support partial-block prefix hits"
            )

        # vLLM's EAGLE/MTP block drop moves the replay point too: the next turn also needs the
        # attention block past the held ones. Once that block is evicted, the hit falls to a block
        # with no GDN state.
        # TODO: delete with the engine's `disable_eagle_block_drop` key (`VLLMEngine._build_engine_args`).
        if (
            scheduler.vllm_config.speculative_config is not None
            and scheduler.use_eagle_block_drop
        ):
            raise ValueError(
                "session_kv_holder needs vLLM's EAGLE block drop off "
                "(speculative_config.disable_eagle_block_drop=True)"
            )

        self._scheduler = scheduler
        kv_cache_manager = scheduler.kv_cache_manager
        self._coordinator = kv_cache_manager.coordinator
        self._block_pool = kv_cache_manager.block_pool
        self._num_kv_cache_groups = kv_cache_manager.num_kv_cache_groups
        self.free_floor_blocks = kv_cache_manager.watermark_blocks + sum(
            cdiv(scheduler.max_num_scheduled_tokens, group.kv_cache_spec.block_size)
            for group in kv_cache_manager.kv_cache_config.kv_cache_groups
        )
        # Requests in vLLM: internal request id -> (request, session, group, prefill seen).
        # The request object outlives scheduler cleanup, so CPU release can read its final
        # block hashes, decode blocks included.
        self._live: dict[str, tuple[Request, str, int, bool]] = {}
        # Held blocks per session, idle longest first.
        self._held: OrderedDict[str, list[Any]] = OrderedDict()
        self._session_groups: dict[str, int] = {}
        self._group_sessions: dict[int, set[str]] = {}
        # Plain ints, so other threads (e.g. a logging endpoint) can read them safely.
        self.num_sessions = 0
        self.num_evicted = 0
        # Distinct held blocks: GRPO siblings hold their shared prompt blocks once each.
        self.num_held_blocks = 0
        self._held_block_refs: Counter[int] = Counter()
        # With an offload connector only. `_count_lost_prefix` and `_evict` read each session's
        # last turn.
        self.num_reusable_prefix_tokens = 0
        self.num_lost_prefix_tokens = 0
        self._last_turns: dict[str, _LastTurn] = {}
        # CPU release hints (with an offload connector only).
        self._offload_connector = offload_connector
        self._cpu_sessions: dict[str, tuple[int, set[BlockHash]]] = {}
        self._released_sessions: set[str] = set()
        self._released_hashes: set[BlockHash] = set()
        self._eviction_hashes: set[BlockHash] = set()
        self._pending_saves: set[int] = set()

    def track(self, internal_request_id: str, session_id: str, group_id: int) -> None:
        """Hold this request's prefix once its prefill finishes."""
        request = self._scheduler.requests[internal_request_id]
        self._live[internal_request_id] = (request, session_id, group_id, False)
        if self._offload_connector is not None:
            group, _ = self._cpu_sessions.setdefault(session_id, (group_id, set()))
            assert group == group_id

    def after_step(self, aborted_request_ids: Collection[str] = ()) -> None:
        """After each engine step: hold the prefix of requests whose prefill finished, mark sessions
        whose request left, and process GPU pressure and CPU release hints.

        A request that left counts as aborted if vLLM aborted it or its id is in
        `aborted_request_ids` (vLLM's ids; the engine also aborts some that vLLM finished).
        """
        for internal_id, (request, session_id, group_id, held) in list(
            self._live.items()
        ):
            if internal_id not in self._scheduler.requests:
                if self._offload_connector is not None:
                    self._cpu_sessions[session_id][1].update(request.block_hashes)
                    self._last_turns[session_id] = _LastTurn(
                        group_id=group_id,
                        num_block_hashes=len(request.block_hashes),
                        last_block_hash=(
                            request.block_hashes[-1] if request.block_hashes else None
                        ),
                        aborted=request.status == RequestStatus.FINISHED_ABORTED
                        or internal_id in aborted_request_ids,
                    )
                del self._live[internal_id]
                if session_id in self._held:
                    self._held.move_to_end(session_id)
            elif not held and request.num_computed_tokens >= request.num_prompt_tokens:
                self._live[internal_id] = (request, session_id, group_id, True)
                if self._offload_connector is not None:
                    self._count_lost_prefix(request, session_id)
                self._hold(request, session_id, group_id)
                if self._offload_connector is not None:
                    self._demote_cpu_copies(request)

        if self._offload_connector is not None:
            self._release_cpu_cache()
        # Nothing runs and requests wait: with an empty batch vLLM skips the watermark, so it refused
        # the head for lack of blocks (or the batch just drained: one cheap extra release).
        # A pending KV load already has destination blocks; it waits for data.
        scheduler = self._scheduler
        if not scheduler.running and any(
            request.status != RequestStatus.WAITING_FOR_REMOTE_KVS
            for request in (*scheduler.skipped_waiting, *scheduler.waiting)
        ):
            free_before = self._block_pool.get_num_free_blocks()
            for session_id in list(self._held):
                self._evict(session_id)
                # GRPO siblings share prompt blocks, so one release may free none.
                if self._block_pool.get_num_free_blocks() > free_before:
                    break
        self._evict_until_free()

    def _evict_until_free(self) -> None:
        """Release sessions with no running request, idle longest first, until enough blocks are free.

        A session whose request is running is skipped: that request still references most of its
        blocks, so releasing it frees little. A session whose next request is still waiting is
        released: its hold is all that keeps those blocks, and keeping it once memory is full stops
        every waiting request from starting.
        """
        running = self._scheduler.running
        # GRPO siblings decode in lockstep, so all running requests can cross a boundary together.
        floor = self.free_floor_blocks + self._num_kv_cache_groups * len(running)
        if self._block_pool.get_num_free_blocks() >= floor:
            return
        running_sessions = {
            self._live[request.request_id][1]
            for request in running
            if request.request_id in self._live
        }
        for session_id in list(self._held):
            if self._block_pool.get_num_free_blocks() >= floor:
                return
            if session_id not in running_sessions:
                self._evict(session_id)

    def _demote_cpu_copies(self, request: Request) -> None:
        """Move this running turn's CPU copies to the evict end: the GPU holds the session again.

            CPU free queue, evict end first:  [s2 copies] [s1 copies]
            s1's prefill is done:             [s1 copies] [s2 copies]

        Copies an idle session or a queued request still needs (a GRPO group's shared prompt) stay.
        """
        running = {
            session
            for _, session, _, prefill_seen in self._live.values()
            if prefill_seen
        }
        active_hashes = set().union(
            *(
                hashes
                for session, (_, hashes) in self._cpu_sessions.items()
                if session not in running
            ),
            *(
                queued.block_hashes
                for queued, _, _, prefill_seen in self._live.values()
                if not prefill_seen
            ),
        )
        self._offload_connector.demote_session_cache(
            set(request.block_hashes), active_hashes
        )

    def _evict(self, session_id: str) -> None:
        """Release an idle session's GPU hold under GPU pressure, and keep its CPU copies longest.

        A GPU hit never moves a block's CPU copy, so a session that ran on GPU hits has the oldest:

            CPU free queue, evict end first:  [s1 copies] [s2 copies]
            _evict("s1"):                     [s2 copies] [s1 copies]

        No refresh when the last request aborted: its cached prefix may be bad.
        """
        last_turn = self._last_turns.get(session_id)
        refresh = self._offload_connector is not None and not (
            last_turn is not None and last_turn.aborted
        )
        if refresh:
            # The order the GPU frees them in `_release`.
            self._offload_connector.refresh_session_cache(
                list(reversed(self._held[session_id]))
            )
        self._release(session_id)
        self.num_evicted += 1

    def release(self, session_ids: list[str] = (), group_ids: list[int] = ()) -> None:
        """Release sessions that make no more calls, and every session of finished groups."""
        released = set(session_ids)
        for group_id in group_ids:
            released |= self._group_sessions.pop(group_id, set())
        # Sorted, not set order: string hashes differ per process, and every TP rank must free
        # blocks in the same order.
        for session_id in sorted(released):
            self._release(session_id)
        self._last_turns = {
            session_id: last_turn
            for session_id, last_turn in self._last_turns.items()
            if session_id not in released and last_turn.group_id not in group_ids
        }
        # A request still before its prefill must not re-hold a released session.
        dropped_groups = set(group_ids)
        for internal_id, (request, session_id, group_id, held) in list(
            self._live.items()
        ):
            if session_id in released or group_id in dropped_groups:
                self._live[internal_id] = (request, session_id, group_id, True)
        if self._offload_connector is not None:
            self._released_sessions.update(set(session_ids) & self._cpu_sessions.keys())
            self._released_sessions.update(
                session
                for session, (group, _) in self._cpu_sessions.items()
                if group in dropped_groups
            )
            self._release_cpu_cache()

    @property
    def has_pending_work(self) -> bool:
        """Whether CPU release still needs engine steps to finish requests or saves."""
        return bool(
            self._released_sessions or self._released_hashes or self._eviction_hashes
        )

    def _release_cpu_cache(self) -> None:
        """Send eviction hints after released requests and their save batch finish."""
        if not self.has_pending_work:
            return
        live_sessions = {session for _, session, _, _ in self._live.values()}
        for session in sorted(self._released_sessions - live_sessions):
            _, hashes = self._cpu_sessions.pop(session)
            self._released_hashes.update(hashes)
            self._released_sessions.remove(session)

        connector = self._offload_connector
        if not self._eviction_hashes:
            if not self._released_hashes:
                return
            self._eviction_hashes, self._released_hashes = self._released_hashes, set()
            # Include finish-time saves queued for the next step. Freeze this
            # batch so unrelated later saves cannot postpone its release forever.
            self._pending_saves = connector.get_pending_save_ids()
        if self._pending_saves & connector.get_pending_save_ids():
            return

        active_hashes = set().union(
            *(hashes for _, hashes in self._cpu_sessions.values())
        )
        for request, _, _, _ in self._live.values():
            active_hashes.update(request.block_hashes)
        released = self._eviction_hashes - active_hashes
        self._eviction_hashes.clear()
        self._pending_saves.clear()
        if released:
            connector.release_session_cache(released, active_hashes)

    def _hold(self, request: Any, session_id: str, group_id: int) -> None:
        # The prompt's last token is recomputed for its logits, so a continuation hits at most
        # num_prompt_tokens - 1 tokens; the lookup returns the attention blocks and, per GDN
        # group, the state block that ends on that aligned boundary. vLLM returns the oldest
        # cached copy of each block, so the hold may take a duplicate of a block this request's
        # table also owns (about one extra block per session while it decodes).
        hit_blocks, _, _ = self._coordinator.find_longest_cache_hit(
            request.block_hashes, request.num_prompt_tokens - 1
        )
        blocks = [b for kv_group in hit_blocks for b in kv_group if not b.is_null]
        # Take the new hold before dropping the old one, so shared prefix blocks stay held.
        self._block_pool.touch(blocks)
        self._release(session_id)
        self._held[session_id] = blocks
        self._held_block_refs.update(block.block_id for block in blocks)
        self.num_held_blocks = len(self._held_block_refs)
        self._session_groups[session_id] = group_id
        self._group_sessions.setdefault(group_id, set()).add(session_id)
        self.num_sessions += 1

    def _release(self, session_id: str) -> None:
        blocks = self._held.pop(session_id, None)
        group_id = self._session_groups.pop(session_id, None)
        if group_id is not None:
            self._group_sessions.get(group_id, set()).discard(session_id)
        if blocks is not None:
            self.num_sessions -= 1
            for block in blocks:
                self._held_block_refs[block.block_id] -= 1
                if self._held_block_refs[block.block_id] == 0:
                    del self._held_block_refs[block.block_id]
            self.num_held_blocks = len(self._held_block_refs)
            self._block_pool.free_blocks(reversed(blocks))

    def _count_lost_prefix(self, request: Request, session_id: str) -> None:
        """Count prefix tokens this turn recomputes although the session's last turn computed them.

        Cached tokens come from the connector's admission record (GPU + CPU hit). Every full block
        of the last turn counts as reusable: `VLLMEngine` keeps a GDN state at every boundary
        (`prefix_cache_retention_interval=None`).

        Example, 1,664-token blocks: the last turn ended at 63,000 tokens (37 full blocks); this
        prompt has 63,464 tokens and continues it; 54,912 tokens (33 blocks) were cached:

            reusable = min(37, (63,464 - 1) // 1,664 = 38) x 1,664 = 61,568
            lost     = 61,568 - 54,912 = 6,656 (4 blocks)

        A prompt that doesn't continue the last turn (a compacted history) counts nothing.
        """
        # TODO: without a KV connector, take the cached tokens from the finished request's
        # num_cached_tokens, which VLLMEngine reads at finish, so lost prefix needs no offload.
        num_cached_tokens = self._offload_connector.pop_cached_tokens(
            request.request_id
        )
        last_turn = self._last_turns.get(session_id)
        if num_cached_tokens is None or last_turn is None:
            return

        num_last_hashes = last_turn.num_block_hashes
        continues_last_turn = (
            num_last_hashes > 0
            and len(request.block_hashes) >= num_last_hashes
            and request.block_hashes[num_last_hashes - 1] == last_turn.last_block_hash
        )
        if not continues_last_turn:
            return

        hash_block_size = self._scheduler.hash_block_size
        block_size = self._scheduler.block_size
        num_reusable_hashes = min(
            num_last_hashes, (request.num_prompt_tokens - 1) // hash_block_size
        )
        reusable = num_reusable_hashes * hash_block_size // block_size * block_size
        self.num_reusable_prefix_tokens += reusable
        self.num_lost_prefix_tokens += max(0, reusable - num_cached_tokens)


class _LastTurn(NamedTuple):
    """What the holder needs from a session's last request that left vLLM."""

    group_id: int
    num_block_hashes: int
    last_block_hash: BlockHash | None
    aborted: bool
