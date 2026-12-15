# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Admission: which generator a new rollout group starts on, and when, by KV room; and which
placed sessions pause when their contexts outgrow the KV cache."""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from torchtitan.config import Configurable
from torchtitan.rl.generator.engine import KVCacheCapacity

# A group is placed while its generator's charged KV, the group's included, stays under this
# share of the generator's blocks, and of its state slots. The rest absorbs placed sessions'
# growth and what the charge leaves out. A paused session resumes under the same share.
_ADMIT_FRACTION = 0.95
# Over this share of either pool, sessions pause until both are at _DRAIN_FRACTION.
_PAUSE_FRACTION = 1.0
_DRAIN_FRACTION = 0.90
# A session paused this long swaps in for idle sessions, so a session that never fits still resumes.
_PAUSE_AGE_BOUND_S = 1800.0
# While work waits, a session idle this long is reclaimed: it leaves the charge and holds nothing
# back. E.g. a hung env, or a session nobody released (a rollout that raised).
_IDLE_RECLAIM_S = 600.0
# A session that has not called, or whose call runs, is charged the mean first prompt of this many
# recent training sessions, and the mean reply over this many recent calls.
_NUM_RECENT_CALLS = 64


class KVRoomAdmission(Configurable):
    """Places new rollout groups on generators by KV room, counts the KV each placed session
    holds or will hold, and pauses sessions when their contexts outgrow it. Engines can't count
    it: they count an idle session's cached KV as free.

    The router's calls, for group 7 of 2 rollouts:

        admission.place(7, num_sessions=2, validation=False)  # -> 1; None: wait
        admission.start_call("r0", session_id="7/0", group_id=7, num_prompt_tokens=4000)  # -> 1
        admission.end_call("r0", num_reply_tokens=500)
        admission.rebalance(now=time.monotonic(), groups_waiting=False)  # -> [] (no call resumed)
        admission.release_session("7/0", group_id=7)  # -> 1, the generator that holds its KV
        admission.release_groups([7])

    What each session of a placed group charges, in blocks (`KVCacheCapacity.session_blocks`)
    and GDN states (`KVCacheCapacity.session_states`):

        a call of it runs      max(latest prompt + mean reply, expected_session_tokens), running
                               (GPU running blocks use real tokens without expected_session_tokens)
        idle between calls     max(last prompt + last reply, expected_session_tokens), idle
        has not called yet     max(group/mean first prompt + mean reply, expected_session_tokens),
                               running (GPU running blocks use group/mean first prompt + mean reply)
        paused or reclaimed    nothing (`paused_fractions` reports its idle charge)

    When ``credit_shared_prompt_prefix`` is set, full attention blocks of a group's first prompt
    are charged once per DP rank rather than once per sibling; each session's credit is capped at
    its own full prompt blocks. Example (``dp_size=8``, ``block_size=2176``, 16 siblings at 6,500
    tokens = 3 blocks raw, 2 full blocks shared): raw ``16 * 3 = 48`` minus ``(16 - 8) * 2 = 16``
    gives ``32`` net blocks.

    It assumes one session per rollout, as the stock rollouter opens: a group of 8 has 8
    sessions. A rollout that opens more (Verifiers' sub-agents, retried attempts) makes the
    group look further along, so its siblings that have not called are under-charged.

    The means are over the last 64 training first prompts and replies, 0 before any; until a
    training session calls, over validation's first prompts. `place` puts a group on a
    generator without paused sessions that has no placed group, or, once a first prompt was
    seen, where

        charged blocks + the group's          <= 95% x num_total_blocks  (GPU + lazy CPU blocks)
        charged running blocks + the group's  <= 95% x num_blocks        (when num_cpu_blocks > 0)
        charged states + the group's          <= 95% x num_state_slots   (states in a pool of their own)

    training on the smallest charged fraction after it, validation on the fewest validation
    sessions. Contexts keep growing after placement. `rebalance` pauses sessions per generator;
    a paused session's next call waits until it resumes (`start_call` returns None):

        any pool > 100%                   pause training sessions, then validation ones
                                          (`_pause_victims`), until all pools are at 90%; an idle
                                          one now (skipped when only GPU running blocks overflow),
                                          a running one when its call returns
        all pools + its charge <= 95%     resume the longest-paused session (no overtaking)
        paused 1800 s                     swap it in for idle sessions, in pause order, within 95%
        no unpaused session left          resume the longest-paused session at once
        idle 600 s while work waits       reclaim it: it leaves the charge and holds back no group;
                                          once it calls again, it waits like a paused session
        a generator with paused sessions  takes no new group (reclaimed sessions don't count)

    A session paused and resumed in the same `rebalance` is not counted as a pause.

    Args:
        capacities: Each generator's KV cache capacity, by generator index.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        credit_shared_prompt_prefix: bool = False
        """Credit full prefix-cached prompt blocks shared across siblings on each DP rank."""
        expected_session_tokens: int = 0
        """Minimum total tokens charged per placed session (called or not) to reserve growth room
        before multi-turn contexts expand; does not inflate GPU running blocks."""

        def __post_init__(self) -> None:
            if self.expected_session_tokens < 0:
                raise ValueError(
                    "expected_session_tokens must be >= 0, got "
                    f"{self.expected_session_tokens}"
                )

    def __init__(self, config: Config, *, capacities: Sequence[KVCacheCapacity]):
        for index, capacity in enumerate(capacities):
            if capacity.num_blocks <= 0:
                raise ValueError(
                    f"generator {index} has no KV blocks for admission to fill: its pool is no "
                    "larger than what its engine keeps free (the watermark and one step). Give "
                    f"the pool more memory, or lower the step's tokens or the watermark: {capacity}"
                )

        self.config = config
        self._capacities = list(capacities)
        self._groups: dict[int, _PlacedGroup] = {}
        self._session_groups: dict[str, int] = {}
        # (group id, session id) of each running or parked call, by request id.
        self._calls: dict[str, tuple[int, str]] = {}
        self._first_prompts: deque[int] = deque(maxlen=_NUM_RECENT_CALLS)
        # Used only until a training session calls, so a validation that runs first (at step 0)
        # still fills generators past one group each.
        self._validation_first_prompts: deque[int] = deque(maxlen=_NUM_RECENT_CALLS)
        self._replies: deque[int] = deque(maxlen=_NUM_RECENT_CALLS)
        self._placements = itertools.count()
        # The `now` of the last `rebalance`: pause and idle times count from it.
        self._clock = 0.0
        # A pause starts a wait for room (so does a reclaimed session's next call); a resume ends one.
        self.num_pauses = 0
        self.num_resumes = 0
        self.num_swaps = 0
        self.num_reclaims = 0

    # ======== Groups ========

    def place(
        self, group_id: int, *, num_sessions: int, validation: bool
    ) -> int | None:
        """Place a new group on a generator it fits (see the class docstring); return that
        generator's index, or None."""
        first_prompts = self._first_prompts or self._validation_first_prompts
        first_prompt_mean = _mean(first_prompts)
        num_groups = [0] * len(self._capacities)
        num_validation_sessions = [0] * len(self._capacities)
        has_paused = [False] * len(self._capacities)
        for group in self._groups.values():
            num_groups[group.generator] += 1
            if group.validation:
                num_validation_sessions[group.generator] += group.num_sessions
            has_paused[group.generator] |= any(
                session.paused_at is not None and not session.reclaimed
                for session in group.sessions.values()
            )

        best, best_key = None, None
        for index, (capacity, charge) in enumerate(
            zip(self._capacities, self._charges(), strict=True)
        ):
            # Paused sessions are already placed, so they get the room first.
            if has_paused[index]:
                continue

            group_charge = self._uncalled_group_charge(
                capacity,
                num_sessions=num_sessions,
                first_prompt_tokens=first_prompt_mean,
            )
            fraction = _fraction(capacity, charge + group_charge)
            # Before any first prompt, wait for one observed prompt before placing past one group.
            fits = num_groups[index] == 0 or (
                bool(first_prompts) and fraction <= _ADMIT_FRACTION
            )
            key = (
                (num_validation_sessions[index], fraction)
                if validation
                else (fraction,)
            )
            if fits and (best_key is None or key < best_key):
                best, best_key = index, key

        if best is not None:
            self._groups[group_id] = _PlacedGroup(
                generator=best,
                num_sessions=num_sessions,
                validation=validation,
                placement=next(self._placements),
            )
        return best

    def generator_of(self, group_id: int) -> int | None:
        """The generator a group is placed on; None if it is not placed, or was released."""
        group = self._groups.get(group_id)
        return None if group is None else group.generator

    def release_groups(self, group_ids: Sequence[int]) -> None:
        """Stop charging finished groups and their sessions; unknown ids are skipped."""
        for group_id in group_ids:
            group = self._groups.pop(group_id, None)
            if group is None:
                continue
            for session_id, session in group.sessions.items():
                del self._session_groups[session_id]
                self._forget_calls(session)

    # ======== Calls and sessions ========

    def start_call(
        self,
        request_id: str,
        *,
        session_id: str | None,
        group_id: int,
        num_prompt_tokens: int,
    ) -> int | None:
        """Charge a starting call to its session; return its group's generator, or None if the
        session is paused: the call waits until `rebalance` returns its id, or `cancel_call`.
        """
        group = self._groups.get(group_id)
        if (
            group is None
            or session_id is None
            or session_id in group.released_session_ids
        ):
            raise ValueError(
                f"call {request_id!r} of group {group_id}, session {session_id!r}: admission "
                "needs a routing session id that release_session did not release, of a group "
                "that acquire_group placed and release_groups did not release"
            )

        session = group.sessions.get(session_id)
        if session is not None and session.parked_request_id is not None:
            raise ValueError(
                f"call {request_id!r} of session {session_id!r} arrived while its call "
                f"{session.parked_request_id!r} waits for the session to resume"
            )

        if session is None:
            group.num_started += 1
            if group.first_prompt_tokens == 0:
                group.first_prompt_tokens = num_prompt_tokens
            first_prompts = (
                self._validation_first_prompts
                if group.validation
                else self._first_prompts
            )
            first_prompts.append(num_prompt_tokens)
            self._session_groups[session_id] = group_id
            session = group.sessions[session_id] = _Session()
        session.num_tokens = num_prompt_tokens
        # Set before parking too, so an older call that ends late can't undo this size.
        session.latest_request_id = request_id
        self._calls[request_id] = (group_id, session_id)

        if session.reclaimed:
            # It calls again, so it waits for room. One paused for room before keeps its place.
            session.reclaimed = False
            if session.paused_at is None:
                self._set_paused(session)
        if session.paused_at is not None:
            session.parked_request_id = request_id
            return None

        session.running_request_ids.add(request_id)
        session.idle_since = None
        return group.generator

    def cancel_call(self, request_id: str) -> None:
        """Forget a call whose caller is gone: still waiting for its paused session, or resumed
        but never sent. Unknown ids are ignored."""
        session = self._pop_call(request_id)
        if session is None:
            return

        if session.parked_request_id == request_id:
            session.parked_request_id = None
        session.running_request_ids.discard(request_id)
        if not session.running_request_ids:
            self._end_turn(session)

    def end_call(self, request_id: str, *, num_reply_tokens: int) -> None:
        """Record an ended call's reply; a call of a released session or group is ignored."""
        session = self._pop_call(request_id)
        if session is None:
            return

        # A call that raised reports 0 tokens: it would pull the mean reply down.
        if num_reply_tokens:
            self._replies.append(num_reply_tokens)
        session.running_request_ids.discard(request_id)
        # An older call that ends late leaves the newest call's prompt as the history.
        if request_id == session.latest_request_id:
            session.num_tokens += num_reply_tokens
        if not session.running_request_ids:
            self._end_turn(session)

    def release_session(self, session_id: str, *, group_id: int) -> int | None:
        """Stop charging a session whose rollout ended; return the generator that holds its KV.

        the session called                its charge goes; a later call of it raises
        it never called                   its group charges one fewer session that has not called
        released before, or unknown       ignored; returns None
        """
        session_group_id = self._session_groups.pop(session_id, None)
        if session_group_id is not None:
            group = self._groups[session_group_id]
            self._forget_calls(group.sessions.pop(session_id))
            group.released_session_ids.add(session_id)
            return group.generator

        group = self._groups.get(group_id)
        if group is not None and session_id not in group.released_session_ids:
            # The rollout ended before its first call.
            group.released_session_ids.add(session_id)
            group.num_started += 1
        return None

    # ======== Pause and resume ========

    def rebalance(self, now: float, *, groups_waiting: bool) -> list[str]:
        """Pause and resume sessions on every generator (see the class docstring); return the
        parked calls of resumed sessions, which may run now.

        Args:
            now: Seconds on a monotonic clock.
            groups_waiting: Whether a group waits to be placed: idle sessions are reclaimed only
                while work waits.
        """
        self._clock = now
        sessions_by_generator: list[list[tuple[_PlacedGroup, _Session]]] = [
            [] for _ in self._capacities
        ]
        for group in self._groups.values():
            for session in group.sessions.values():
                if not session.running_request_ids and session.idle_since is None:
                    session.idle_since = now
                sessions_by_generator[group.generator].append((group, session))

        # Each generator's pass changes only its own sessions, so the others' charges stay valid.
        charges = self._charges()
        resumed_calls: list[str] = []
        for generator, sessions in enumerate(sessions_by_generator):
            charge = self._pause(
                generator,
                sessions,
                charges[generator],
                groups_waiting=groups_waiting,
            )
            resumed_calls += self._resume(generator, sessions, charge)
        return resumed_calls

    def _pause(
        self,
        generator: int,
        sessions: list[tuple[_PlacedGroup, _Session]],
        charge: _Charge,
        *,
        groups_waiting: bool,
    ) -> _Charge:
        """Pause sessions while any pool is over _PAUSE_FRACTION, and reclaim hung ones while
        work waits; return the generator's `charge` after."""
        capacity = self._capacities[generator]
        # Track sessions leaving at turn end so target reflects projected charge without mutating
        # live charge until their calls finish.
        turn_end_paused: set[int] = {
            id(session) for _, session in sessions if session.pause_at_turn_end
        }
        target = charge
        if turn_end_paused:
            groups_with_turn_end_pauses = {
                id(group): group
                for group, session in sessions
                if session.pause_at_turn_end
            }
            for group in groups_with_turn_end_pauses.values():
                live_group = self._group_charge(capacity, group)
                projected_group = self._group_charge(
                    capacity, group, extra_excluded=turn_end_paused
                )
                target = target - live_group + projected_group

        if _fraction(capacity, target) > _PAUSE_FRACTION:
            for group, session in self._pause_victims(sessions):
                if _fraction(capacity, target) <= _DRAIN_FRACTION:
                    break
                # With CPU offload, pausing an idle session frees no GPU running blocks; skip
                # idle victims when only GPU running blocks exceed _DRAIN_FRACTION.
                if (
                    capacity.num_cpu_blocks > 0
                    and not session.running_request_ids
                    and target.num_blocks / capacity.num_total_blocks <= _DRAIN_FRACTION
                    and (
                        capacity.num_state_slots is None
                        or target.num_states / capacity.num_state_slots
                        <= _DRAIN_FRACTION
                    )
                ):
                    continue

                if session.running_request_ids:
                    before = self._group_charge(
                        capacity, group, extra_excluded=turn_end_paused
                    )
                    turn_end_paused.add(id(session))
                    after = self._group_charge(
                        capacity, group, extra_excluded=turn_end_paused
                    )
                    target = target - before + after
                    session.pause_at_turn_end = True
                else:
                    before_live = self._group_charge(capacity, group)
                    before_target = self._group_charge(
                        capacity, group, extra_excluded=turn_end_paused
                    )
                    self._set_paused(session)
                    after_live = self._group_charge(capacity, group)
                    after_target = self._group_charge(
                        capacity, group, extra_excluded=turn_end_paused
                    )
                    charge = charge - before_live + after_live
                    target = target - before_target + after_target

        work_waits = groups_waiting or any(
            session.paused_at is not None and not session.reclaimed
            for _, session in sessions
        )
        if work_waits:
            # Paused or not: one paused for room that then makes no call waits for nothing either.
            for group, session in sessions:
                if (
                    session.reclaimed
                    or session.running_request_ids
                    or session.parked_request_id is not None
                    or self._clock - session.idle_since <= _IDLE_RECLAIM_S
                ):
                    continue

                if session.paused_at is None:
                    before = self._group_charge(capacity, group)
                    session.reclaimed = True
                    after = self._group_charge(capacity, group)
                    charge = charge - before + after
                else:
                    session.reclaimed = True
                self.num_reclaims += 1
        return charge

    def _resume(
        self,
        generator: int,
        sessions: list[tuple[_PlacedGroup, _Session]],
        charge: _Charge,
    ) -> list[str]:
        """Resume paused sessions, longest paused first, while they fit; return their parked
        calls."""
        capacity = self._capacities[generator]
        paused = sorted(
            (
                (group, session)
                for group, session in sessions
                if session.paused_at is not None
            ),
            key=lambda pair: pair[1].paused_at,
        )
        any_unpaused = any(
            session.paused_at is None and not session.reclaimed
            for _, session in sessions
        )
        resumed: set[int] = set()
        resumed_calls = []
        for group, session in paused:
            # A session with a parked call resumes running. A reclaimed one stays out until it calls.
            if session.parked_request_id is not None:
                running = True
            elif session.reclaimed:
                continue
            else:
                running = False

            extra_included = {id(session): running}
            before_group = self._group_charge(capacity, group)
            after_group = self._group_charge(
                capacity, group, extra_included=extra_included
            )
            after_resume = charge - before_group + after_group
            fits = _fraction(capacity, after_resume) <= _ADMIT_FRACTION
            if not fits and any_unpaused:
                if self._clock - session.paused_at <= _PAUSE_AGE_BOUND_S:
                    break

                swap = self._swap_victims(
                    sessions,
                    capacity,
                    charge=charge,
                    resumed_group=group,
                    resumed_session=session,
                    resumed_running=running,
                    resumed=resumed,
                )
                if swap is None:
                    break

                for victim_group, victim in swap:
                    before_victim = self._group_charge(capacity, victim_group)
                    self._set_paused(victim)
                    after_victim = self._group_charge(capacity, victim_group)
                    charge = charge - before_victim + after_victim
                self.num_swaps += 1

            before_group = self._group_charge(capacity, group)
            if session.paused_at == self._clock:
                # Paused earlier in this `rebalance`: it never waited.
                self.num_pauses -= 1
            else:
                self.num_resumes += 1
            session.paused_at = None
            if session.parked_request_id is not None:
                session.running_request_ids.add(session.parked_request_id)
                session.idle_since = None
                resumed_calls.append(session.parked_request_id)
                session.parked_request_id = None
            after_group = self._group_charge(capacity, group)
            charge = charge - before_group + after_group
            any_unpaused = True
            resumed.add(id(session))
        return resumed_calls

    def _pause_victims(
        self, sessions: list[tuple[_PlacedGroup, _Session]]
    ) -> list[tuple[_PlacedGroup, _Session]]:
        """Unpaused sessions in pause order: training before validation, idle before running,
        then the newest group first, then the smallest. A group trains once all its rollouts end,
        so a paused session holds back its whole group: pausing the newest group delays the
        least finished work.

            groups 3 (older), 5 (newer); idle g3/s0 200k tokens, idle g5/s0 250k, idle g5/s1 30k,
            running g5/s2 10k  ->  g5/s1, g5/s0, g3/s0, g5/s2
        """
        candidates = [
            (group, session)
            for group, session in sessions
            if session.paused_at is None
            and not session.reclaimed
            and not session.pause_at_turn_end
        ]
        return sorted(
            candidates,
            key=lambda pair: (
                pair[0].validation,
                bool(pair[1].running_request_ids),
                -pair[0].placement,
                pair[1].num_tokens,
            ),
        )

    def _swap_victims(
        self,
        sessions: list[tuple[_PlacedGroup, _Session]],
        capacity: KVCacheCapacity,
        *,
        charge: _Charge,
        resumed_group: _PlacedGroup,
        resumed_session: _Session,
        resumed_running: bool,
        resumed: set[int],
    ) -> list[tuple[_PlacedGroup, _Session]] | None:
        """Idle training sessions, in `_pause_victims` order, whose pause makes room for
        `resumed_session` under _ADMIT_FRACTION; None if they can't. Sessions resumed in this
        `rebalance` (`resumed`, by `id`) are not swapped back out."""
        victims: list[tuple[_PlacedGroup, _Session]] = []
        extra_included = {id(resumed_session): resumed_running}
        excluded: set[int] = set()
        before_resumed = self._group_charge(capacity, resumed_group)
        after_resumed = self._group_charge(
            capacity, resumed_group, extra_included=extra_included
        )
        after = charge - before_resumed + after_resumed
        for group, session in self._pause_victims(sessions):
            if _fraction(capacity, after) <= _ADMIT_FRACTION:
                break
            if group.validation or session.running_request_ids:
                break
            if id(session) in resumed:
                continue

            included = extra_included if group is resumed_group else None
            before_group = self._group_charge(
                capacity, group, extra_included=included, extra_excluded=excluded
            )
            excluded.add(id(session))
            after_group = self._group_charge(
                capacity, group, extra_included=included, extra_excluded=excluded
            )
            victims.append((group, session))
            after = after - before_group + after_group
        return victims if _fraction(capacity, after) <= _ADMIT_FRACTION else None

    def _set_paused(self, session: _Session) -> None:
        session.paused_at = self._clock
        self.num_pauses += 1

    def _end_turn(self, session: _Session) -> None:
        """Its last call is over, returned or cancelled: it is idle, and pauses now if `_pause`
        picked it while the call ran."""
        if session.idle_since is None:
            session.idle_since = self._clock
        if session.pause_at_turn_end:
            session.pause_at_turn_end = False
            self._set_paused(session)

    # ======== Gauges ========

    def charged_kv_fractions(self) -> list[float]:
        """Per generator, its charged blocks over its total (GPU + lazy CPU) blocks; paused excluded."""
        return [
            charge.num_blocks / capacity.num_total_blocks
            for capacity, charge in zip(self._capacities, self._charges(), strict=True)
        ]

    def charged_state_fractions(self) -> list[float]:
        """Per generator whose GDN states have a pool of their own, its charged states over
        that pool's slots; empty if none has one."""
        return [
            charge.num_states / capacity.num_state_slots
            for capacity, charge in zip(self._capacities, self._charges(), strict=True)
            if capacity.num_state_slots is not None
        ]

    def paused_fractions(self) -> list[float]:
        """Per generator, the idle charge of its paused and reclaimed sessions over its fuller
        pool: what the engine may still keep cached for them."""
        paused = [_Charge() for _ in self._capacities]
        for group in self._groups.values():
            capacity = self._capacities[group.generator]
            for session in group.sessions.values():
                if session.paused_at is not None or session.reclaimed:
                    # Report real cached size (unfloored) that the engine may still hold.
                    paused[group.generator] += _Charge(
                        num_blocks=capacity.session_blocks(
                            session.num_tokens, running=False
                        ),
                        num_states=capacity.session_states(running=False),
                    )
        return [
            _fraction(capacity, charge)
            for capacity, charge in zip(self._capacities, paused, strict=True)
        ]

    def longest_pause_s(self) -> float:
        """How long the longest-paused session has waited for room, as of the last `rebalance`."""
        return max(
            (
                self._clock - session.paused_at
                for group in self._groups.values()
                for session in group.sessions.values()
                if session.paused_at is not None and not session.reclaimed
            ),
            default=0.0,
        )

    @property
    def num_paused_sessions(self) -> int:
        """Sessions paused to wait for room (reclaimed ones not included)."""
        return sum(
            session.paused_at is not None and not session.reclaimed
            for group in self._groups.values()
            for session in group.sessions.values()
        )

    @property
    def num_reclaimed_sessions(self) -> int:
        return sum(
            session.reclaimed
            for group in self._groups.values()
            for session in group.sessions.values()
        )

    def generator_lines(self) -> list[str]:
        """One line per generator, for a per-step log: charged fractions of its pools, the
        paused charge, and its paused and reclaimed sessions.

            generator 3: kv 0.95, gpu_running 0.72, states 0.40, paused 0.07, 6 paused, 1 reclaimed
        """
        paused_fractions = self.paused_fractions()
        num_paused = [0] * len(self._capacities)
        num_reclaimed = [0] * len(self._capacities)
        for group in self._groups.values():
            for session in group.sessions.values():
                num_reclaimed[group.generator] += session.reclaimed
                num_paused[group.generator] += (
                    session.paused_at is not None and not session.reclaimed
                )

        lines = []
        for index, (capacity, charge) in enumerate(
            zip(self._capacities, self._charges(), strict=True)
        ):
            gpu_running = (
                f", gpu_running {charge.num_running_blocks / capacity.num_blocks:.2f}"
                if capacity.num_cpu_blocks > 0
                else ""
            )
            states = (
                ""
                if capacity.num_state_slots is None
                else f", states {charge.num_states / capacity.num_state_slots:.2f}"
            )
            lines.append(
                f"generator {index}: kv {charge.num_blocks / capacity.num_total_blocks:.2f}"
                f"{gpu_running}{states}, "
                f"paused {paused_fractions[index]:.2f}, {num_paused[index]} paused, "
                f"{num_reclaimed[index]} reclaimed"
            )
        return lines

    # ======== Helpers ========

    def _full_prompt_blocks(self, capacity: KVCacheCapacity, num_tokens: int) -> int:
        return sum(
            num_tokens // block_size for block_size in capacity.attention_block_sizes
        )

    def _shared_credit(self, credits: list[int], *, dp_size: int) -> int:
        """Credit shared prompt blocks beyond one copy per DP rank.

        Dropping the ``dp_size`` largest entries keeps one full copy per DP rank and
        guarantees credit never exceeds any session's own full prompt blocks.
        """
        if not self.config.credit_shared_prompt_prefix or len(credits) <= dp_size:
            return 0
        return sum(sorted(credits)[:-dp_size])

    def _group_first_prompt(self, group: _PlacedGroup) -> int:
        if group.first_prompt_tokens > 0:
            return group.first_prompt_tokens
        first_prompts = self._first_prompts or self._validation_first_prompts
        return _mean(first_prompts)

    def _uncalled_sessions_charge(
        self,
        capacity: KVCacheCapacity,
        *,
        num_sessions: int,
        first_prompt_tokens: int,
    ) -> _Charge:
        mean_reply = _mean(self._replies)
        total_tokens = max(
            first_prompt_tokens + mean_reply, self.config.expected_session_tokens
        )
        running_tokens = first_prompt_tokens + mean_reply
        return _Charge(
            num_blocks=num_sessions
            * capacity.session_blocks(total_tokens, running=True),
            num_running_blocks=num_sessions
            * capacity.session_blocks(running_tokens, running=True),
            num_states=num_sessions * capacity.session_states(running=True),
        )

    def _uncalled_group_charge(
        self,
        capacity: KVCacheCapacity,
        *,
        num_sessions: int,
        first_prompt_tokens: int,
    ) -> _Charge:
        raw = self._uncalled_sessions_charge(
            capacity,
            num_sessions=num_sessions,
            first_prompt_tokens=first_prompt_tokens,
        )
        shared = self._full_prompt_blocks(capacity, first_prompt_tokens)
        credit = self._shared_credit([shared] * num_sessions, dp_size=capacity.dp_size)
        return _Charge(
            num_blocks=raw.num_blocks - credit,
            num_running_blocks=raw.num_running_blocks - credit,
            num_states=raw.num_states,
        )

    def _group_charge(
        self,
        capacity: KVCacheCapacity,
        group: _PlacedGroup,
        *,
        extra_included: dict[int, bool] | None = None,
        extra_excluded: set[int] | None = None,
    ) -> _Charge:
        """Exact net charge of one group, with optional hypothetical include/exclude overrides."""
        first_prompt = self._group_first_prompt(group)
        group_shared = self._full_prompt_blocks(capacity, first_prompt)

        group_charge = _Charge()
        total_credits: list[int] = []
        running_credits: list[int] = []
        for session in group.sessions.values():
            session_key = id(session)
            if extra_excluded is not None and session_key in extra_excluded:
                continue
            if extra_included is not None and session_key in extra_included:
                is_running = extra_included[session_key]
            elif session.paused_at is not None or session.reclaimed:
                continue
            else:
                is_running = bool(session.running_request_ids)

            group_charge += self._session_charge(capacity, session, running=is_running)
            session_credit = min(
                group_shared, self._full_prompt_blocks(capacity, session.num_tokens)
            )
            total_credits.append(session_credit)
            if is_running:
                running_credits.append(session_credit)

        # Sessions that have not called yet; retried attempts can open more than the group.
        # TODO: count started rollouts, not sessions, so a rollout's extra sessions don't
        #   shrink its siblings' charge. Needs the rollout with each call; Verifiers' generation
        #   server doesn't get it yet (the TODO at its rollouter's session release).
        num_not_called = max(0, group.num_sessions - group.num_started)
        if num_not_called > 0:
            group_charge += self._uncalled_sessions_charge(
                capacity,
                num_sessions=num_not_called,
                first_prompt_tokens=first_prompt,
            )
            total_credits.extend([group_shared] * num_not_called)
            running_credits.extend([group_shared] * num_not_called)

        total_credit = self._shared_credit(total_credits, dp_size=capacity.dp_size)
        running_credit = self._shared_credit(running_credits, dp_size=capacity.dp_size)
        return _Charge(
            num_blocks=group_charge.num_blocks - total_credit,
            num_running_blocks=group_charge.num_running_blocks - running_credit,
            num_states=group_charge.num_states,
        )

    def _charges(self) -> list[_Charge]:
        """Each generator's unpaused sessions' blocks and GDN states, those that have not called
        included."""
        charges = [_Charge() for _ in self._capacities]
        for group in self._groups.values():
            charges[group.generator] += self._group_charge(
                self._capacities[group.generator], group
            )
        return charges

    def _session_charge(
        self, capacity: KVCacheCapacity, session: _Session, *, running: bool
    ) -> _Charge:
        """What a started session charges: total blocks floored at ``expected_session_tokens``,
        GPU running blocks using real tokens only."""
        mean_reply = _mean(self._replies) if running else 0
        real_tokens = session.num_tokens + mean_reply
        total_tokens = max(real_tokens, self.config.expected_session_tokens)
        return _Charge(
            num_blocks=capacity.session_blocks(total_tokens, running=running),
            num_running_blocks=(
                capacity.session_blocks(real_tokens, running=True) if running else 0
            ),
            num_states=capacity.session_states(running=running),
        )

    def _pop_call(self, request_id: str) -> _Session | None:
        """Forget a running or parked call; return its session, or None if it was released."""
        call = self._calls.pop(request_id, None)
        if call is None:
            return None
        group_id, session_id = call
        group = self._groups.get(group_id)
        return None if group is None else group.sessions.get(session_id)

    def _forget_calls(self, session: _Session) -> None:
        for request_id in session.running_request_ids:
            self._calls.pop(request_id, None)
        if session.parked_request_id is not None:
            self._calls.pop(session.parked_request_id, None)


@dataclass(kw_only=True, slots=True)
class _Session:
    """One started session of a placed group."""

    num_tokens: int = 0
    """Its latest call's prompt, plus that call's reply once it ended."""

    latest_request_id: str = ""

    running_request_ids: set[str] = field(default_factory=set)
    """Its calls that started and have not ended; a retry can overlap the call it repeats."""

    paused_at: float | None = None
    """When it paused, on the `rebalance` clock; None while unpaused."""

    reclaimed: bool = False
    """Idle _IDLE_RECLAIM_S while work waited: out of the charge, and it holds back no group,
    until it calls again. A session paused for room keeps its `paused_at` through it."""

    pause_at_turn_end: bool = False
    """Picked to pause while its call ran: it pauses when the call returns."""

    parked_request_id: str | None = None
    """A call that waits for this paused session to resume."""

    idle_since: float | None = None
    """When its last call returned, on the `rebalance` clock; None while a call runs."""


@dataclass(kw_only=True, slots=True)
class _PlacedGroup:
    """A placed rollout group: every call of its sessions goes to `generator`."""

    generator: int
    num_sessions: int
    """Sessions the group opens: its size."""

    validation: bool

    placement: int
    """Its place in placement order: the newest group's sessions pause first."""

    num_started: int = 0
    """Sessions that called, released ones included, plus rollouts released before their
    first call."""

    first_prompt_tokens: int = 0
    """Prompt length of this group's first call; used for per-group shared-prefix credit."""

    sessions: dict[str, _Session] = field(default_factory=dict)
    """Started sessions not released, by routing session id."""

    released_session_ids: set[str] = field(default_factory=set)
    """Sessions `release_session` released; `start_call` raises for their later calls."""


@dataclass(kw_only=True, slots=True, frozen=True)
class _Charge:
    """KV blocks and GDN states: what a session, or a generator's sessions, charge."""

    num_blocks: int = 0
    num_running_blocks: int = 0
    num_states: int = 0

    def __add__(self, other: _Charge) -> _Charge:
        return _Charge(
            num_blocks=self.num_blocks + other.num_blocks,
            num_running_blocks=self.num_running_blocks + other.num_running_blocks,
            num_states=self.num_states + other.num_states,
        )

    def __sub__(self, other: _Charge) -> _Charge:
        return _Charge(
            num_blocks=self.num_blocks - other.num_blocks,
            num_running_blocks=self.num_running_blocks - other.num_running_blocks,
            num_states=self.num_states - other.num_states,
        )


def _fraction(capacity: KVCacheCapacity, charge: _Charge) -> float:
    """The fuller pool's share: GPU+CPU blocks, active GPU running blocks when lazy CPU offload
    is enabled, or the GDN states' own pool when they have one."""
    fraction = charge.num_blocks / capacity.num_total_blocks
    if capacity.num_cpu_blocks > 0:
        fraction = max(fraction, charge.num_running_blocks / capacity.num_blocks)
    if capacity.num_state_slots is not None:
        fraction = max(fraction, charge.num_states / capacity.num_state_slots)
    return fraction


def _mean(values: deque[int]) -> int:
    return sum(values) // len(values) if values else 0
