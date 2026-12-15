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

        a call of it runs      its latest prompt + the mean reply, running
        idle between calls     its last prompt + that call's reply, idle
        has not called yet     the mean first prompt + the mean reply, running
        paused or reclaimed    nothing (`paused_fractions` reports its idle charge)

    It assumes one session per rollout, as the stock rollouter opens: a group of 8 has 8
    sessions. A rollout that opens more (Verifiers' sub-agents, retried attempts) makes the
    group look further along, so its siblings that have not called are under-charged.

    The means are over the last 64 training first prompts and replies, 0 before any; until a
    training session calls, over validation's first prompts. `place` puts a group on a
    generator without paused sessions that has no placed group, or, once a first prompt was
    seen, where

        charged blocks + the group's  <= 95% x num_blocks
        charged states + the group's  <= 95% x num_state_slots    (states in a pool of their own)

    training on the smallest charged fraction after it, validation on the fewest validation
    sessions. Contexts keep growing after placement. `rebalance` pauses sessions per generator;
    a paused session's next call waits until it resumes (`start_call` returns None):

        either pool > 100%                pause training sessions, then validation ones
                                          (`_pause_victims`), until both are at 90%; an idle one
                                          now, a running one when its call returns
        both pools + its charge <= 95%    resume the longest-paused session (no overtaking)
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
        admit_fraction: float = _ADMIT_FRACTION
        """Max charged KV fraction for placing a new group or resuming a paused session."""
        pause_fraction: float = _PAUSE_FRACTION
        """Charged KV fraction above which sessions pause until ``drain_fraction``."""
        drain_fraction: float = _DRAIN_FRACTION
        """Target charged KV fraction when pausing overloaded sessions."""
        credit_shared_prompt_prefix: bool = False
        """Credit full prefix-cached prompt blocks shared across siblings on each DP rank."""
        expected_session_tokens: int = 0
        """Minimum tokens charged per placed session (called or not) to reserve growth room
        before multi-turn contexts expand (e.g. 20,000 for 30-turn coding rollouts)."""

        def __post_init__(self) -> None:
            if not (
                0.0
                < self.drain_fraction
                <= self.admit_fraction
                <= self.pause_fraction
                <= 1.0
            ):
                raise ValueError(
                    "Need 0 < drain_fraction <= admit_fraction <= pause_fraction <= 1, got "
                    f"drain={self.drain_fraction}, admit={self.admit_fraction}, pause={self.pause_fraction}"
                )
            if self.expected_session_tokens < 0:
                raise ValueError(
                    f"expected_session_tokens must be >= 0, got {self.expected_session_tokens}"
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
        num_new_session_tokens = max(
            first_prompt_mean + _mean(self._replies),
            self.config.expected_session_tokens,
        )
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
                num_tokens=num_new_session_tokens,
                first_prompt_tokens=first_prompt_mean,
            )
            fraction = _fraction(capacity, charge + group_charge)
            # Before any first prompt, a group that has not called charges 0 blocks.
            fits = num_groups[index] == 0 or (
                bool(first_prompts) and fraction <= self.config.admit_fraction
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
        session is paused: the call waits until `rebalance` returns its id, or `cancel_call`."""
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
        active_counts = {
            id(group): self._group_active_count(group)
            for group in self._groups.values()
        }
        running_counts = {
            id(group): self._group_running_count(group)
            for group in self._groups.values()
        }
        resumed_calls: list[str] = []
        for generator, sessions in enumerate(sessions_by_generator):
            charge = self._pause(
                generator,
                sessions,
                charges[generator],
                active_counts=active_counts,
                running_counts=running_counts,
                groups_waiting=groups_waiting,
            )
            resumed_calls += self._resume(
                generator,
                sessions,
                charge,
                active_counts=active_counts,
                running_counts=running_counts,
            )
        return resumed_calls

    def _pause(
        self,
        generator: int,
        sessions: list[tuple[_PlacedGroup, _Session]],
        charge: _Charge,
        *,
        active_counts: dict[int, int],
        running_counts: dict[int, int],
        groups_waiting: bool,
    ) -> _Charge:
        """Pause sessions while either pool is over pause_fraction, and reclaim hung ones while
        work waits; return the generator's `charge` after."""
        capacity = self._capacities[generator]
        # Track projected active/running counts separately so turn-end pauses don't change live counts.
        target_active = dict(active_counts)
        target_running = dict(running_counts)

        # Running sessions picked earlier leave the charge when their call returns.
        leaving = _Charge()
        for group, session in sessions:
            if session.pause_at_turn_end:
                gid = id(group)
                leaving += self._session_delta(
                    capacity,
                    group,
                    session,
                    running=True,
                    active_count=target_active[gid],
                    running_count=target_running[gid],
                )
                target_active[gid] = max(0, target_active[gid] - 1)
                target_running[gid] = max(0, target_running[gid] - 1)

        target = charge - leaving
        if _fraction(capacity, target) > self.config.pause_fraction:
            for group, session in self._pause_victims(sessions):
                if _fraction(capacity, target) <= self.config.drain_fraction:
                    break
                # With CPU offload, pausing an idle session frees no GPU running blocks; skip
                # idle victims when only GPU running blocks exceed drain_fraction.
                if (
                    capacity.num_cpu_blocks > 0
                    and not session.running_request_ids
                    and target.num_blocks / capacity.total_blocks
                    <= self.config.drain_fraction
                    and (
                        capacity.num_state_slots is None
                        or target.num_states / capacity.num_state_slots
                        <= self.config.drain_fraction
                    )
                ):
                    continue

                gid = id(group)
                if session.running_request_ids:
                    target -= self._session_delta(
                        capacity,
                        group,
                        session,
                        running=True,
                        active_count=target_active[gid],
                        running_count=target_running[gid],
                    )
                    target_active[gid] = max(0, target_active[gid] - 1)
                    target_running[gid] = max(0, target_running[gid] - 1)
                    session.pause_at_turn_end = True
                else:
                    target_delta = self._session_delta(
                        capacity,
                        group,
                        session,
                        running=False,
                        active_count=target_active[gid],
                        running_count=target_running[gid],
                    )
                    charge_delta = self._session_delta(
                        capacity,
                        group,
                        session,
                        running=False,
                        active_count=active_counts[gid],
                        running_count=running_counts[gid],
                    )
                    target -= target_delta
                    charge -= charge_delta
                    target_active[gid] = max(0, target_active[gid] - 1)
                    active_counts[gid] = max(0, active_counts[gid] - 1)
                    self._set_paused(session)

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
                    gid = id(group)
                    charge -= self._session_delta(
                        capacity,
                        group,
                        session,
                        running=False,
                        active_count=active_counts[gid],
                        running_count=running_counts[gid],
                    )
                    active_counts[gid] = max(0, active_counts[gid] - 1)
                session.reclaimed = True
                self.num_reclaims += 1
        return charge

    def _resume(
        self,
        generator: int,
        sessions: list[tuple[_PlacedGroup, _Session]],
        charge: _Charge,
        *,
        active_counts: dict[int, int],
        running_counts: dict[int, int],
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

            gid = id(group)
            session_charge = self._session_delta(
                capacity,
                group,
                session,
                running=running,
                active_count=active_counts[gid] + 1,
                running_count=running_counts[gid] + int(running),
            )
            fits = _fraction(capacity, charge + session_charge) <= self.config.admit_fraction
            if not fits and any_unpaused:
                if self._clock - session.paused_at <= _PAUSE_AGE_BOUND_S:
                    break

                swap = self._swap_victims(
                    sessions,
                    capacity,
                    charge=charge,
                    needed=session_charge,
                    active_counts=active_counts,
                    running_counts=running_counts,
                    resumed_group=group,
                    resumed_running=running,
                    resumed=resumed,
                )
                if swap is None:
                    break

                for victim_group, victim in swap:
                    vgid = id(victim_group)
                    charge -= self._session_delta(
                        capacity,
                        victim_group,
                        victim,
                        running=False,
                        active_count=active_counts[vgid],
                        running_count=running_counts[vgid],
                    )
                    active_counts[vgid] = max(0, active_counts[vgid] - 1)
                    self._set_paused(victim)
                # Recompute resumed session delta after swap may have paused siblings.
                session_charge = self._session_delta(
                    capacity,
                    group,
                    session,
                    running=running,
                    active_count=active_counts[gid] + 1,
                    running_count=running_counts[gid] + int(running),
                )
                self.num_swaps += 1

            if session.paused_at == self._clock:
                # Paused earlier in this `rebalance`: it never waited.
                self.num_pauses -= 1
            else:
                self.num_resumes += 1
            session.paused_at = None
            charge += session_charge
            active_counts[gid] += 1
            if running:
                running_counts[gid] += 1
            any_unpaused = True
            resumed.add(id(session))

            if session.parked_request_id is not None:
                session.running_request_ids.add(session.parked_request_id)
                session.idle_since = None
                resumed_calls.append(session.parked_request_id)
                session.parked_request_id = None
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
        needed: _Charge,
        active_counts: dict[int, int],
        running_counts: dict[int, int],
        resumed_group: _PlacedGroup,
        resumed_running: bool,
        resumed: set[int],
    ) -> list[tuple[_PlacedGroup, _Session]] | None:
        """Idle training sessions, in `_pause_victims` order, whose pause makes room for `needed`
        under admit_fraction; None if they can't. Sessions resumed in this `rebalance`
        (`resumed`, by `id`) are not swapped back out."""
        victims: list[tuple[_PlacedGroup, _Session]] = []
        sim_active = dict(active_counts)
        sim_running = dict(running_counts)
        sim_active[id(resumed_group)] += 1
        if resumed_running:
            sim_running[id(resumed_group)] += 1
        after = charge + needed
        for group, session in self._pause_victims(sessions):
            if _fraction(capacity, after) <= self.config.admit_fraction:
                break
            if group.validation or session.running_request_ids:
                break
            if id(session) in resumed:
                continue

            gid = id(group)
            victims.append((group, session))
            after -= self._session_delta(
                capacity,
                group,
                session,
                running=False,
                active_count=sim_active[gid],
                running_count=sim_running[gid],
            )
            sim_active[gid] = max(0, sim_active[gid] - 1)
        return victims if _fraction(capacity, after) <= self.config.admit_fraction else None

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
        """Per generator, its charged blocks over its total (GPU + CPU) blocks; paused excluded."""
        return [
            charge.num_blocks / capacity.total_blocks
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
                    paused[group.generator] += self._session_charge(
                        capacity, session, running=False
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

            generator 3: kv 0.95, states 0.40, paused 0.07, 6 paused, 1 reclaimed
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
            states = (
                ""
                if capacity.num_state_slots is None
                else f", states {charge.num_states / capacity.num_state_slots:.2f}"
            )
            lines.append(
                f"generator {index}: kv {charge.num_blocks / capacity.total_blocks:.2f}{states}, "
                f"paused {paused_fractions[index]:.2f}, {num_paused[index]} paused, "
                f"{num_reclaimed[index]} reclaimed"
            )
        return lines

    # ======== Helpers ========

    def _shared_prompt_blocks(
        self, capacity: KVCacheCapacity, first_prompt_tokens: int
    ) -> int:
        if not self.config.credit_shared_prompt_prefix or first_prompt_tokens <= 0:
            return 0
        return sum(
            first_prompt_tokens // block_size
            for block_size in capacity.attention_block_sizes
        )

    def _group_prefix_credit(
        self, capacity: KVCacheCapacity, *, first_prompt_tokens: int, num_active: int
    ) -> int:
        shared = self._shared_prompt_blocks(capacity, first_prompt_tokens)
        return max(0, num_active - capacity.dp_size) * shared

    def _group_first_prompt(self, group: _PlacedGroup) -> int:
        if group.first_prompt_tokens > 0:
            return group.first_prompt_tokens
        first_prompts = self._first_prompts or self._validation_first_prompts
        return _mean(first_prompts)

    def _group_active_count(self, group: _PlacedGroup) -> int:
        started_active = sum(
            1
            for session in group.sessions.values()
            if session.paused_at is None and not session.reclaimed
        )
        return started_active + max(0, group.num_sessions - group.num_started)

    def _group_running_count(self, group: _PlacedGroup) -> int:
        return sum(
            1
            for session in group.sessions.values()
            if session.paused_at is None
            and not session.reclaimed
            and session.running_request_ids
        )

    def _uncalled_group_charge(
        self,
        capacity: KVCacheCapacity,
        *,
        num_sessions: int,
        num_tokens: int,
        first_prompt_tokens: int,
    ) -> _Charge:
        raw_blocks = num_sessions * capacity.session_blocks(num_tokens, running=True)
        credit = self._group_prefix_credit(
            capacity, first_prompt_tokens=first_prompt_tokens, num_active=num_sessions
        )
        net_blocks = max(0, raw_blocks - credit)
        # Uncalled sessions are not on GPU yet; only active calls consume GPU running blocks
        # when CPU offload is enabled. Without CPU offload, total_blocks == num_blocks.
        return _Charge(
            num_blocks=net_blocks,
            running_blocks=0 if capacity.num_cpu_blocks > 0 else net_blocks,
            num_states=num_sessions * capacity.session_states(running=True),
        )

    def _session_delta(
        self,
        capacity: KVCacheCapacity,
        group: _PlacedGroup,
        session: _Session,
        *,
        running: bool,
        active_count: int,
        running_count: int,
    ) -> _Charge:
        """Net charge change when one session joins or leaves a group at ``active_count``."""
        raw = self._session_charge(capacity, session, running=running)
        shared = self._shared_prompt_blocks(capacity, self._group_first_prompt(group))
        total_credit_delta = shared if active_count > capacity.dp_size else 0
        running_credit_delta = (
            shared
            if running
            and (
                (running_count > capacity.dp_size)
                if capacity.num_cpu_blocks > 0
                else (active_count > capacity.dp_size)
            )
            else 0
        )
        return _Charge(
            num_blocks=max(0, raw.num_blocks - total_credit_delta),
            running_blocks=max(0, raw.running_blocks - running_credit_delta)
            if running
            else 0,
            num_states=raw.num_states,
        )

    def _charges(self) -> list[_Charge]:
        """Each generator's unpaused sessions' blocks and GDN states, those that have not called
        included."""
        first_prompts = self._first_prompts or self._validation_first_prompts
        first_prompt_mean = _mean(first_prompts)
        num_new_session_tokens = max(
            first_prompt_mean + _mean(self._replies),
            self.config.expected_session_tokens,
        )
        charges = [_Charge() for _ in self._capacities]
        for group in self._groups.values():
            capacity = self._capacities[group.generator]
            group_charge = _Charge()
            active_in_group = 0
            running_in_group = 0
            for session in group.sessions.values():
                if session.paused_at is not None or session.reclaimed:
                    continue
                is_running = bool(session.running_request_ids)
                active_in_group += 1
                running_in_group += int(is_running)
                group_charge += self._session_charge(
                    capacity, session, running=is_running
                )

            # Sessions that have not called yet; retried attempts can open more than the group.
            # TODO: count started rollouts, not sessions, so a rollout's extra sessions don't
            #   shrink its siblings' charge. Needs the rollout with each call; Verifiers' generation
            #   server doesn't get it yet (the TODO at its rollouter's session release).
            num_not_called = max(0, group.num_sessions - group.num_started)
            active_in_group += num_not_called
            uncalled_blocks = num_not_called * capacity.session_blocks(
                num_new_session_tokens, running=True
            )
            group_charge += _Charge(
                num_blocks=uncalled_blocks,
                running_blocks=0 if capacity.num_cpu_blocks > 0 else uncalled_blocks,
                num_states=num_not_called * capacity.session_states(running=True),
            )
            first_prompt = self._group_first_prompt(group)
            total_credit = self._group_prefix_credit(
                capacity, first_prompt_tokens=first_prompt, num_active=active_in_group
            )
            running_credit = (
                self._group_prefix_credit(
                    capacity,
                    first_prompt_tokens=first_prompt,
                    num_active=running_in_group,
                )
                if capacity.num_cpu_blocks > 0
                else total_credit
            )
            charges[group.generator] += _Charge(
                num_blocks=max(0, group_charge.num_blocks - total_credit),
                running_blocks=max(0, group_charge.running_blocks - running_credit),
                num_states=group_charge.num_states,
            )
        return charges

    def _session_charge(
        self, capacity: KVCacheCapacity, session: _Session, *, running: bool
    ) -> _Charge:
        """What a started session charges: running, its latest prompt + the mean reply; idle,
        its size. Floored at ``expected_session_tokens`` when configured."""
        num_tokens = max(
            session.num_tokens + (_mean(self._replies) if running else 0),
            self.config.expected_session_tokens,
        )
        blocks = capacity.session_blocks(num_tokens, running=running)
        return _Charge(
            num_blocks=blocks,
            running_blocks=blocks if running else 0,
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
    running_blocks: int = 0
    num_states: int = 0

    def __add__(self, other: _Charge) -> _Charge:
        return _Charge(
            num_blocks=self.num_blocks + other.num_blocks,
            running_blocks=self.running_blocks + other.running_blocks,
            num_states=self.num_states + other.num_states,
        )

    def __sub__(self, other: _Charge) -> _Charge:
        return _Charge(
            num_blocks=self.num_blocks - other.num_blocks,
            running_blocks=self.running_blocks - other.running_blocks,
            num_states=self.num_states - other.num_states,
        )


def _fraction(capacity: KVCacheCapacity, charge: _Charge) -> float:
    """The fuller pool's share: GPU+CPU blocks, active GPU running blocks when CPU offload is
    enabled, or the GDN states' own pool when they have one."""
    fraction = charge.num_blocks / capacity.total_blocks
    if capacity.num_cpu_blocks > 0:
        fraction = max(fraction, charge.running_blocks / capacity.num_blocks)
    if capacity.num_state_slots is not None:
        fraction = max(fraction, charge.num_states / capacity.num_state_slots)
    return fraction


def _mean(values: deque[int]) -> int:
    return sum(values) // len(values) if values else 0
