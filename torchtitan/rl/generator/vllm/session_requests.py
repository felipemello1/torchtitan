# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run each multi-turn session as one vLLM request, so a turn computes only its new tokens."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from vllm import LLMEngine, SamplingParams
from vllm.config import VllmConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.metrics.stats import PrefillStats
from vllm.v1.request import Request, RequestStatus, StreamingUpdate

from torchtitan.config import Configurable
from torchtitan.rl.generator.types import EngineRequest
from torchtitan.rl.generator.vllm.session_kv_holder import get_free_floor_blocks


@dataclass(slots=True)
class _Session:
    """A session's vLLM request, and the rollout group it belongs to."""

    request: Request
    group_id: int


class VLLMSessionRequests(Configurable):
    """Keeps one vLLM request per multi-turn session alive between its turns (a tool call, an env
    step). The next turn goes on from the request's KV and recurrent states.

    With a request per turn, the next turn starts from a cached block boundary, so it computes old
    tokens again. Example with 16-token blocks: a 50-token prompt, an 8-token reply, then 5 new tokens:

        a request per turn    turn 2 computes tokens 48 to 62
        one request (this)    turn 2 computes tokens 58 to 62

    What `add_turn` does with a prompt:

        history + new tokens             the session's request goes on with the new tokens
        another text prompt              the request ends, and a new one starts as a request per turn does
        a prompt with images             the request ends; returns False: the caller adds an ordinary request
        the last turn still generates    returns False: the caller adds an ordinary request

    An idle session holds its KV blocks and one of vLLM's `max_num_seqs` slots. `after_step` ends idle
    sessions, idle longest first, when either runs short. The next turn of an ended session is a new
    request, which reuses the blocks that are still in vLLM's prefix cache.

    Every method runs on every rank's engine thread in the same order, so the TP ranks' schedulers
    stay identical.

    Args:
        engine: This rank's in-process engine, built with `create_session_scheduler`.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    def __init__(self, config: Config, *, engine: LLMEngine) -> None:
        del config
        scheduler = engine.engine_core.engine_core.scheduler
        if scheduler.vllm_config.speculative_config is not None:
            raise ValueError("session requests do not support speculative decoding")
        # A second step in flight would run a token sampled after the stop token.
        max_concurrent_batches = scheduler.vllm_config.max_concurrent_batches
        if max_concurrent_batches > 2:
            raise ValueError(
                "session requests support one step in flight when a turn ends, got "
                f"max_concurrent_batches={max_concurrent_batches} "
                "(async_scheduling_depth > 2 or pipeline parallel)"
            )
        self._engine = engine
        self._scheduler: SessionScheduler = scheduler
        self._sessions: dict[str, _Session] = {}
        self.num_evicted = 0

        self._kv_cache_manager = scheduler.kv_cache_manager
        self.free_floor_blocks = get_free_floor_blocks(scheduler)

    @property
    def num_sessions(self) -> int:
        return len(self._sessions)

    def add_turn(
        self,
        engine_request: EngineRequest,
        sampling_params: SamplingParams,
        *,
        priority: int,
        cache_salt: str | None,
    ) -> bool:
        """Add the session's next turn. Returns False, with nothing added, if the turn needs an
        ordinary request: its session still generates, or its prompt has images."""
        session_id = engine_request.routing_session_id
        session = self._sessions.get(session_id)
        if session is not None and not self._is_idle(session):
            return False

        # TODO: resume image prompts too, so their turns also compute only new tokens. vLLM's update takes
        # the new images' features, which `VLLMEngine._prompt_to_engine_input` builds for whole prompts.
        if engine_request.prompt.images:
            if session is not None:
                # Later prompts keep the image, so this request would never go on.
                self._end(session_id)
            return False

        # ======== Go on with the session's request, or start a new one ========
        prompt_token_ids = engine_request.prompt.token_ids
        input_token_ids = prompt_token_ids

        if session is not None:
            history = session.request.all_token_ids[:]
            continues_history = (
                len(history) < len(prompt_token_ids) < self._scheduler.max_model_len
                and prompt_token_ids[: len(history)] == history
            )
            if continues_history and session.request.cache_salt == cache_salt:
                # vLLM drops the last sampled token and takes it back from the new tokens.
                input_token_ids = prompt_token_ids[len(history) - 1 :]
            else:
                self._end(session_id)
                session = None

        # ======== The steps of vLLM's `LLMEngine.add_request`, with `resumable` ========
        # Recheck them on a vLLM upgrade.
        engine = self._engine
        [engine_input] = engine.renderer.render_cmpl(
            [{"prompt_token_ids": input_token_ids, "cache_salt": cache_salt}]
        )
        core_request = engine.input_processor.process_inputs(
            engine_request.request_id,
            engine_input,
            sampling_params,
            supported_tasks=engine.get_supported_tasks(),
            arrival_time=engine_request.arrival_time,
            priority=priority,
            resumable=True,
        )
        if session is None:
            engine.input_processor.assign_request_id(core_request)
        else:
            core_request.external_req_id = engine_request.request_id
            core_request.request_id = session.request.request_id

        # The output processor sees one ordinary request per turn, which ends with the turn.
        output_request = copy.copy(core_request)
        output_request.resumable = False
        engine.output_processor.add_request(output_request, prompt=None)
        engine.engine_core.add_request(core_request)

        if session is None:
            self._sessions[session_id] = _Session(
                request=self._scheduler.requests[core_request.request_id],
                group_id=engine_request.group_id,
            )
        return True

    def after_step(self) -> None:
        """After each engine step: end idle sessions, idle longest first, until the next step has room."""
        scheduler = self._scheduler
        num_running, num_waiting = scheduler.get_request_counts()
        if num_running == 0 and num_waiting > 0:
            # Nothing runs and a request waits: vLLM had no blocks or no slot for it. The same holds for
            # one step after the last running request ends.
            if scheduler.idle_requests:
                self._evict_longest_idle()
            elif scheduler.kv_holding_waiting:
                scheduler.recompute_last_waiting_request()

        # Running requests can all cross a block boundary in one step. Every request takes a slot, idle
        # ones too.
        free_floor = (
            self.free_floor_blocks
            + self._kv_cache_manager.num_kv_cache_groups * num_running
            + scheduler.get_num_blocks_for_first_waiting_request()
        )
        while scheduler.idle_requests and (
            self._kv_cache_manager.block_pool.get_num_free_blocks() < free_floor
            or num_running + num_waiting + len(scheduler.idle_requests)
            > scheduler.max_num_active_reqs
        ):
            self._evict_longest_idle()

    def release(self, session_ids: list[str], group_ids: list[int]) -> None:
        """End sessions that make no more calls, and every session of finished groups. A session that
        still generates ends with its turn."""
        released = set(session_ids)
        released.update(
            session_id
            for session_id, session in self._sessions.items()
            if session.group_id in group_ids
        )
        # Sorted, not set order: string hashes differ per process, and every TP rank must free
        # blocks in the same order.
        for session_id in sorted(released & self._sessions.keys()):
            session = self._sessions[session_id]
            if self._is_idle(session):
                self._end(session_id)
            else:
                session.request.resumable = False
                del self._sessions[session_id]

    def _is_idle(self, session: _Session) -> bool:
        return session.request.request_id in self._scheduler.idle_requests

    def _evict_longest_idle(self) -> None:
        request_id = next(iter(self._scheduler.idle_requests))
        self._end(
            next(
                session_id
                for session_id, session in self._sessions.items()
                if session.request.request_id == request_id
            )
        )
        self.num_evicted += 1

    def _end(self, session_id: str) -> None:
        """End an idle session: vLLM frees its blocks and its slot."""
        session = self._sessions.pop(session_id)
        self._scheduler.finish_idle_request(session.request.request_id)


class SessionScheduler(Scheduler):
    """vLLM's scheduler, for `VLLMSessionRequests`' requests: they stop at the end of a turn, wait idle for
    the next one, and go on.

    vLLM's streaming-input requests (`Request.resumable`) do the same. This class changes three things:

    - A turn's last token runs once. With async scheduling, the step after the stop token is already in
      flight when the turn ends. KV can take that token again; a recurrent state would count it twice.
    - Idle requests leave the queues, which `schedule` walks on every step: with 64 idle requests it takes
      0.03 ms instead of 0.13 ms.
    - A resumed turn reports the tokens it did not compute as cached.

    TODO(https://github.com/vllm-project/vllm/issues/75149): vLLM runs that token twice. Drop the
    overrides once it resumes after the token and keeps idle requests out of its queues.

    TODO: compute a turn's new tokens in one step. vLLM ends a step at up to two block boundaries on the
    way, to cache the recurrent state there. Without those stops, it caches the state of another token
    count under a boundary's hash, and a later request starts from a wrong state.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Idle longest first: request id -> number of tokens its KV and recurrent states cover.
        self.idle_requests: dict[str, int] = {}

    def finish_idle_request(self, request_id: str) -> None:
        del self.idle_requests[request_id]
        self.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)

    def recompute_last_waiting_request(self) -> None:
        """Free the blocks of the lowest-priority waiting request that holds some, so that the others can
        start. It then waits like a new request, and starts from the prefix cache."""
        *_, request = self.kv_holding_waiting
        self.kv_holding_waiting.remove_request(request)
        self._free_request_blocks(request)
        request.num_computed_tokens = 0
        # The worker frees the request's slot, as for a preempted request.
        self.reset_preempted_req_ids.add(request.request_id)
        self.waiting.add_request(request)

    def get_num_blocks_for_first_waiting_request(self) -> int:
        """How many blocks vLLM wants free, besides its watermark, to start the request it tries next. It
        starts a request only when the whole prompt fits, and tries no other before that."""
        waiting = self.kv_holding_waiting or self.waiting
        if not waiting:
            return 0
        request = waiting.peek_request()
        # The arguments of `KVCacheManager.allocate_slots`' check, without prefix cache hits.
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=request.num_tokens,
            new_computed_blocks=self.kv_cache_manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_local_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=request.num_tokens,
            apply_admission_cap=True,
            prefill_end=request.num_prompt_tokens,
        )

    def get_num_unfinished_requests(self) -> int:
        # vLLM subtracts the idle requests from its queues, which don't hold them here.
        return super().get_num_unfinished_requests() + len(self.idle_requests)

    def _handle_stopped_request(self, request: Request) -> bool:
        finished = super()._handle_stopped_request(request)
        if not finished:
            # `num_in_flight_tokens`: 1 if the next step already runs the turn's last token, else 0.
            self.idle_requests[request.request_id] = (
                request.num_computed_tokens + request.num_in_flight_tokens
            )
        return finished

    def _enqueue_waiting_request(self, request: Request) -> None:
        if request.request_id not in self.idle_requests:
            super()._enqueue_waiting_request(request)

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> bool:
        if not super()._update_request_as_session(session, update):
            return False
        session.num_computed_tokens = self.idle_requests.pop(session.request_id)

        # vLLM fills these only for a request that starts from the prefix cache.
        session.prefill_stats = PrefillStats()
        session.prefill_stats.set(
            num_prompt_tokens=session.num_prompt_tokens,
            num_local_cached_tokens=session.num_computed_tokens,
            num_external_cached_tokens=0,
        )
        self._enqueue_waiting_request(session)
        return True


class AsyncSessionScheduler(AsyncScheduler, SessionScheduler):
    """`SessionScheduler` under vLLM's async scheduling."""


def create_session_scheduler(
    vllm_config: VllmConfig, *args: Any, **kwargs: Any
) -> Scheduler:
    """The `EngineArgs.scheduler_cls` for `VLLMSessionRequests`."""
    # vLLM resolves automatic async scheduling after TorchTitan creates the EngineArgs.
    scheduler_cls = (
        AsyncSessionScheduler
        if vllm_config.scheduler_config.async_scheduling
        else SessionScheduler
    )
    return scheduler_cls(vllm_config, *args, **kwargs)
