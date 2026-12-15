# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest

from torchtitan.rl.generator.engine import KVCacheCapacity
from torchtitan.rl.routing.admission import KVRoomAdmission


def _capacity():
    """100 blocks of 10 tokens; a GDN state is 2 blocks, 1 per idle session, 3 per running one."""
    return KVCacheCapacity(
        num_blocks=100,
        attention_block_sizes=(10,),
        blocks_per_state=2,
        num_idle_states=1,
        num_running_states=3,
    )


def _admission(*capacities: KVCacheCapacity) -> KVRoomAdmission:
    return KVRoomAdmission.Config().build(capacities=capacities)


def _charged_blocks(admission: KVRoomAdmission, generator: int = 0) -> int:
    return admission._charges()[generator].num_blocks


def test_a_generator_with_no_kv_blocks_to_fill_raises():
    # The engine keeps its whole pool free (its watermark and one step): nothing to place on.
    empty = KVCacheCapacity(
        num_blocks=0,
        attention_block_sizes=(1,),
        blocks_per_state=0,
        num_idle_states=0,
        num_running_states=0,
    )
    with pytest.raises(ValueError, match="generator 1 has no KV blocks"):
        _admission(_capacity(), empty)


def test_before_any_first_prompt_each_generator_takes_one_group():
    admission = _admission(_capacity(), _capacity())

    assert admission.place(0, num_sessions=1, validation=False) == 0
    assert admission.place(1, num_sessions=1, validation=False) == 1
    # Neither group has called: their charge is unknown, so no third group yet.
    assert admission.place(2, num_sessions=1, validation=False) is None
    # Before any call, a waiting session charges 0 tokens: its states only.
    assert _charged_blocks(admission) == 3 * 2

    # Both charge ceil(100 / 10) + 6 = 16 once a first prompt is known; a tie goes to 0.
    admission.start_call("r0", session_id="0/0", group_id=0, num_prompt_tokens=100)
    assert admission.place(2, num_sessions=1, validation=False) == 0


def test_places_a_group_where_its_blocks_fit():
    admission = _admission(_capacity(), _capacity())
    admission.place(0, num_sessions=1, validation=False)
    admission.place(1, num_sessions=1, validation=False)
    # Running: ceil(400 / 10) + 3 x 2 = 46 blocks on 0; ceil(100 / 10) + 6 = 16 on 1.
    admission.start_call("r0", session_id="0/0", group_id=0, num_prompt_tokens=400)
    admission.start_call("r1", session_id="1/0", group_id=1, num_prompt_tokens=100)

    # A new session: the mean first prompt, 250 tokens, = 31 blocks. Charged after it:
    # 46 + 31 = 77 of 100 blocks on 0, 16 + 31 = 47 on 1. The smaller fraction wins.
    assert admission.place(2, num_sessions=1, validation=False) == 1
    # 2 sessions fit neither: 46 + 62 = 108 and 16 + 31 + 62 = 109 blocks are over 95.
    assert admission.place(3, num_sessions=2, validation=False) is None
    # A release frees room.
    admission.release_groups([0])
    assert admission.place(3, num_sessions=2, validation=False) == 0
    # The gauge: charged blocks over blocks, 2 x 31 on 0 and 16 + 31 on 1.
    assert admission.charged_kv_fractions() == [
        pytest.approx(0.62),
        pytest.approx(0.47),
    ]


def test_a_group_that_fits_the_blocks_but_not_the_state_slots_waits():
    # SGLang with unified memory off: 10 slots for the states, 1 per idle session, 3 per running one.
    capacity = KVCacheCapacity(
        num_blocks=1000,
        attention_block_sizes=(10,),
        blocks_per_state=0,
        num_idle_states=1,
        num_running_states=3,
        num_state_slots=10,
    )
    admission = _admission(capacity)
    admission.place(0, num_sessions=2, validation=False)
    admission.start_call("r0", session_id="0/0", group_id=0, num_prompt_tokens=100)
    # Running, and not called yet: 3 states each, 6 of 10 slots, but 20 of 1,000 blocks.
    assert admission.charged_state_fractions() == [pytest.approx(0.6)]
    assert admission.charged_kv_fractions() == [pytest.approx(0.02)]

    # 2 more sessions: 20 more blocks fit, 6 more states don't: 12 > 95% x 10.
    assert admission.place(1, num_sessions=2, validation=False) is None
    # Idle, 0/0 keeps 1 state: 1 + 3 + 6 = 10 is still over.
    admission.end_call("r0", num_reply_tokens=50)
    assert admission.place(1, num_sessions=2, validation=False) is None
    # One session fits: 1 + 3 + 3 = 7.
    assert admission.place(1, num_sessions=1, validation=False) == 0


def test_charges_prompt_and_reply_and_counts_overlapping_calls():
    admission = _admission(_capacity())
    admission.place(0, num_sessions=2, validation=False)

    # s0 runs: ceil(40 / 10) + 6 = 10. s1 has not called: the mean first prompt, 40 -> 10.
    admission.start_call("r0", session_id="s0", group_id=0, num_prompt_tokens=40)
    assert _charged_blocks(admission) == 10 + 10
    # Idle: its prompt + reply, ceil(60 / 10) + 1 x 2 = 8. s1: 40 + mean reply 20 -> 12.
    admission.end_call("r0", num_reply_tokens=20)
    assert _charged_blocks(admission) == 8 + 12

    # A retry overlaps the call it repeats: the newest prompt + the mean reply,
    # 75 + 20 -> 16. The older call ending late leaves it running.
    admission.start_call("r1", session_id="s0", group_id=0, num_prompt_tokens=70)
    admission.start_call("r2", session_id="s0", group_id=0, num_prompt_tokens=75)
    assert _charged_blocks(admission) == 16 + 12
    admission.end_call("r1", num_reply_tokens=30)
    # The mean reply is now 25: s0 runs at 75 + 25 = 100 -> 16, s1 at 40 + 25 -> 13.
    assert _charged_blocks(admission) == 16 + 13
    admission.end_call("r2", num_reply_tokens=5)
    # s0 idle at 75 + 5 = 80 -> 10; the mean reply (20 + 30 + 5) // 3 = 18 -> s1 at 58, 12.
    assert _charged_blocks(admission) == 10 + 12
    # A call that raised ends with 0 tokens; the mean reply skips it.
    admission.start_call("r5", session_id="s0", group_id=0, num_prompt_tokens=80)
    admission.end_call("r5", num_reply_tokens=0)
    assert list(admission._replies) == [20, 30, 5]

    # A retried rollout opens a third session in a group of 2: nothing waits any more.
    admission.start_call("r3", session_id="s1", group_id=0, num_prompt_tokens=40)
    admission.start_call("r4", session_id="s2", group_id=0, num_prompt_tokens=40)
    # s1 and s2 run at 40 + 18 -> 12 each.
    assert _charged_blocks(admission) == 10 + 12 + 12
    assert admission.release_session("s0", group_id=0) == 0
    assert _charged_blocks(admission) == 12 + 12


def test_late_releases_are_no_ops_and_late_calls_raise():
    admission = _admission(_capacity())
    admission.place(0, num_sessions=1, validation=False)
    admission.start_call("r0", session_id="s0", group_id=0, num_prompt_tokens=40)

    admission.release_groups([0])

    # The call's end and the session's release arrive after the group's release.
    admission.end_call("r0", num_reply_tokens=20)
    assert admission.release_session("s0", group_id=0) is None
    admission.end_call("unknown", num_reply_tokens=1)
    admission.release_groups([0, 5])
    assert admission.charged_kv_fractions() == [0.0]
    # A call of a released group raises to its caller.
    with pytest.raises(ValueError, match="group 0"):
        admission.start_call("r1", session_id="s0", group_id=0, num_prompt_tokens=40)

    # So does a call of a released session: its history is not a new first prompt.
    admission.place(1, num_sessions=2, validation=False)
    admission.start_call("r2", session_id="s1", group_id=1, num_prompt_tokens=60)
    assert admission.release_session("s1", group_id=1) == 0
    with pytest.raises(ValueError, match="session 's1'"):
        admission.start_call("r3", session_id="s1", group_id=1, num_prompt_tokens=4000)
    assert list(admission._first_prompts) == [40, 60]


def test_validation_first_prompts_stay_out_of_the_training_mean():
    admission = _admission(_capacity(), _capacity())
    admission.place(-1, num_sessions=1, validation=True)
    admission.start_call("v0", session_id="-1/0", group_id=-1, num_prompt_tokens=900)
    # Validation's 900-token first prompt sizes the new group: it fits only on generator 1.
    assert admission.place(0, num_sessions=1, validation=False) == 1
    admission.start_call("r0", session_id="0/0", group_id=0, num_prompt_tokens=100)
    assert list(admission._first_prompts) == [100]


def test_validation_first_prompts_count_until_a_training_session_calls():
    # A step-0 validation runs before any training call: its first prompts size new groups.
    admission = _admission(_token_capacity(10_000))
    for group_id in (-1, -2):
        assert admission.place(group_id, num_sessions=2, validation=True) == 0
        for i in range(2):
            admission.start_call(
                f"{group_id}/r{i}",
                session_id=f"{group_id}/s{i}",
                group_id=group_id,
                num_prompt_tokens=1_000,
            )
    # 4 running sessions of 1,000 tokens, and a group of 2 charged the mean 1,000 each.
    assert admission.place(-3, num_sessions=2, validation=True) == 0
    assert _charged_blocks(admission) == 6_000

    # Once a training session calls, its first prompt alone sets the mean: 4,000 running, then
    # group -3 (2 x 100) and group 0 (100 running, 100 not called).
    assert admission.place(0, num_sessions=2, validation=False) == 0
    admission.start_call("t0", session_id="0/s0", group_id=0, num_prompt_tokens=100)
    assert _charged_blocks(admission) == 4_400


def test_validation_goes_to_the_fewest_validation_sessions():
    admission = _admission(_token_capacity(1_000), _token_capacity(1_000))
    admission.place(0, num_sessions=1, validation=False)
    admission.start_call("r0", session_id="0/0", group_id=0, num_prompt_tokens=100)
    admission.end_call("r0", num_reply_tokens=0)
    # Generator 1 is empty: the smaller charged fraction.
    assert admission.place(-1, num_sessions=1, validation=True) == 1

    admission.start_call("r1", session_id="0/0", group_id=0, num_prompt_tokens=500)
    admission.end_call("r1", num_reply_tokens=0)
    # With the new group, generator 0 is fuller (600 of 1,000 vs 200), but it has no
    # validation session.
    assert admission.place(-2, num_sessions=1, validation=True) == 0


def test_a_rollout_that_ends_before_its_first_call_stops_charging():
    admission = _admission(_capacity())
    admission.place(0, num_sessions=2, validation=False)
    admission.start_call("r0", session_id="s0", group_id=0, num_prompt_tokens=100)
    # s0 runs: 10 + 6; s1 has not called: the mean first prompt, 10 + 6.
    assert _charged_blocks(admission) == 32

    # s1's env failed before its first call; a repeated release counts once.
    assert admission.release_session("s1", group_id=0) is None
    assert admission.release_session("s1", group_id=0) is None

    assert _charged_blocks(admission) == 16


# ======== Pause and resume ========


def _token_capacity(
    num_blocks: int = 10_000, *, num_state_slots: int | None = None
) -> KVCacheCapacity:
    """`num_blocks` KV tokens (page size 1). With `num_state_slots`, GDN states in a pool of
    their own, 2 per idle session and 5 per running one; else no states."""
    return KVCacheCapacity(
        num_blocks=num_blocks,
        attention_block_sizes=(1,),
        blocks_per_state=0,
        num_idle_states=0 if num_state_slots is None else 2,
        num_running_states=0 if num_state_slots is None else 5,
        num_state_slots=num_state_slots,
    )


def _idle_sessions(
    admission: KVRoomAdmission,
    sizes: list[int],
    *,
    group_id: int = 0,
    validation: bool = False,
    first_prompt_tokens: int | None = None,
) -> None:
    """Place a group with one idle session per size (in tokens), named f"g{group_id}/s{i}".
    Replies are 0 tokens, so a running call charges its prompt. With `first_prompt_tokens`,
    each session's first call has that prompt (later groups are charged for it), and its
    second one its size."""
    assert (
        admission.place(group_id, num_sessions=len(sizes), validation=validation)
        is not None
    )
    for i, size in enumerate(sizes):
        prompts = [size] if first_prompt_tokens is None else [first_prompt_tokens, size]
        for turn, num_prompt_tokens in enumerate(prompts):
            request_id = f"g{group_id}/r{i}/{turn}"
            admission.start_call(
                request_id,
                session_id=f"g{group_id}/s{i}",
                group_id=group_id,
                num_prompt_tokens=num_prompt_tokens,
            )
            admission.end_call(request_id, num_reply_tokens=0)


def _seed_first_prompt(admission: KVRoomAdmission, num_tokens: int = 10) -> None:
    """Run one call of a 1-session training group, so new sessions are charged `num_tokens`."""
    admission.place(10**6, num_sessions=1, validation=False)
    admission.start_call(
        "seed", session_id="seed", group_id=10**6, num_prompt_tokens=num_tokens
    )
    admission.end_call("seed", num_reply_tokens=0)
    admission.release_groups([10**6])


def _call_again(
    admission: KVRoomAdmission, session_ids: list[str], *, num_tokens: int
) -> None:
    for session_id in session_ids:
        admission.start_call(
            "again", session_id=session_id, group_id=0, num_prompt_tokens=num_tokens
        )
        admission.end_call("again", num_reply_tokens=0)


def _rebalance(
    admission: KVRoomAdmission, now: float, *, groups_waiting: bool = False
) -> list[str]:
    return admission.rebalance(now=now, groups_waiting=groups_waiting)


# 21 idle sessions of 490 - i tokens hold 10,080 > 10,000 tokens.
_OVER = [490 - i for i in range(21)]


def test_pause_drains_to_90_percent_then_resumes_the_longest_paused_up_to_95():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, _OVER)

    assert _rebalance(admission, 0.0) == []

    # Pause the 3 smallest (g0/s20, s19, s18): 10,080 - 1,413 = 8,667 <= 90% of 10,000. Then
    # one paused session fits back under 95%: 8,667 + 472 (s18) = 9,139.
    assert admission.num_paused_sessions == 2
    assert admission.charged_kv_fractions() == [pytest.approx(0.9139)]
    assert (
        admission.start_call(
            "next18", session_id="g0/s18", group_id=0, num_prompt_tokens=1
        )
        == 0
    )
    assert (
        admission.start_call(
            "next20", session_id="g0/s20", group_id=0, num_prompt_tokens=500
        )
        is None
    )


def test_a_session_paused_earlier_resumes_once_newer_ones_drain_to_90_percent():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, _OVER)
    _rebalance(admission, 0.0)  # g0/s19 and s20 paused, 9,139

    # g0/s0 grows by 900: 10,039 > 10,000. Pausing s18, s17, s16 drains to 8,620 <= 9,000, so
    # s19, paused longest, fits back under 95%: 8,620 + 471 = 9,091. s20 doesn't (9,561).
    _call_again(admission, ["g0/s0"], num_tokens=1_390)
    _rebalance(admission, 1.0)

    assert admission.charged_kv_fractions() == [pytest.approx(0.9091)]
    assert (
        admission.start_call(
            "next19", session_id="g0/s19", group_id=0, num_prompt_tokens=1
        )
        == 0
    )
    assert (
        admission.start_call(
            "next16", session_id="g0/s16", group_id=0, num_prompt_tokens=1
        )
        is None
    )


def test_only_the_generator_over_its_kv_pauses_its_sessions():
    admission = _admission(_token_capacity(), _token_capacity())
    _idle_sessions(admission, [100] * 5, group_id=0)
    _idle_sessions(admission, _OVER, group_id=1)

    _rebalance(admission, 0.0)

    # Generator 0 holds 500 tokens; generator 1 pauses g1/s19 and s20, as above.
    assert admission.num_paused_sessions == 2
    assert admission.charged_kv_fractions() == [
        pytest.approx(0.05),
        pytest.approx(0.9139),
    ]
    assert (
        admission.start_call("g0", session_id="g0/s4", group_id=0, num_prompt_tokens=1)
        == 0
    )
    assert (
        admission.start_call("g1", session_id="g1/s20", group_id=1, num_prompt_tokens=1)
        is None
    )


def test_a_state_pool_over_its_slots_pauses_while_kv_has_room():
    # 40 state slots, 2 per idle session: 21 idle sessions take 42 (105%), and 210 of 10,000 KV
    # tokens.
    admission = _admission(_token_capacity(num_state_slots=40))
    _idle_sessions(admission, [10] * 21)

    _rebalance(admission, 0.0)

    # 3 pause to reach 36 slots (90%); then one resumes under 38 (95%).
    assert admission.num_paused_sessions == 2
    assert admission.charged_state_fractions() == [pytest.approx(0.95)]
    assert admission.charged_kv_fractions() == [pytest.approx(0.019)]


def test_validation_sessions_pause_after_training_sessions():
    admission = _admission(_token_capacity())
    _seed_first_prompt(admission)
    _idle_sessions(admission, [1_000] * 2, group_id=-1, validation=True)
    _idle_sessions(admission, [420] * 20)

    _rebalance(admission, 0.0)

    # 2,000 + 8,400 = 10,400: 4 training sessions pause to 8,720 (one resumes, 9,140), though
    # the validation ones are larger.
    assert admission.num_paused_sessions == 3
    assert (
        admission.start_call("v", session_id="g-1/s0", group_id=-1, num_prompt_tokens=1)
        == 0
    )


def test_the_newest_groups_sessions_pause_first():
    admission = _admission(_token_capacity())
    _seed_first_prompt(admission)
    admission.place(0, num_sessions=11, validation=False)
    admission.place(1, num_sessions=10, validation=False)
    # 11 x 460 + 10 x 500 = 10,060 > 10,000; group 1 is newer and its sessions are larger.
    for group_id, num_sessions, num_tokens in ((0, 11, 460), (1, 10, 500)):
        for i in range(num_sessions):
            request_id = f"g{group_id}/r{i}"
            admission.start_call(
                request_id,
                session_id=f"g{group_id}/s{i}",
                group_id=group_id,
                num_prompt_tokens=num_tokens,
            )
            admission.end_call(request_id, num_reply_tokens=0)

    _rebalance(admission, 0.0)

    # 3 of group 1 pause (8,560 <= 9,000), then one resumes under 9,500: 9,060.
    assert admission.num_paused_sessions == 2
    assert admission.charged_kv_fractions() == [pytest.approx(0.906)]
    assert all(
        admission.start_call(
            f"again{i}", session_id=f"g0/s{i}", group_id=0, num_prompt_tokens=1
        )
        == 0
        for i in range(11)
    )


def test_validation_sessions_pause_after_running_training_sessions():
    admission = _admission(_token_capacity())
    _seed_first_prompt(admission)
    _idle_sessions(admission, [1_000] * 2, group_id=-1, validation=True)
    admission.place(0, num_sessions=18, validation=False)
    for i in range(18):  # 18 running x 450 + 2,000 = 10,100, over 10,000
        admission.start_call(
            f"r{i}", session_id=f"s{i}", group_id=0, num_prompt_tokens=450
        )

    _rebalance(admission, 0.0)

    # Running training sessions are picked to pause at their turn's end; the idle validation
    # ones stay.
    assert admission.num_paused_sessions == 0
    admission.end_call("r0", num_reply_tokens=0)
    assert admission.num_paused_sessions == 1
    assert (
        admission.start_call("v", session_id="g-1/s0", group_id=-1, num_prompt_tokens=1)
        == 0
    )


def test_running_sessions_pause_when_their_call_returns():
    admission = _admission(_token_capacity())
    admission.place(0, num_sessions=19, validation=False)
    for i in range(19):  # 19 running x (520 + i) = 10,051, none idle
        admission.start_call(
            f"r{i}", session_id=f"s{i}", group_id=0, num_prompt_tokens=520 + i
        )

    _rebalance(admission, 0.0)
    assert admission.num_paused_sessions == 0

    # s0 was picked (smallest); it pauses as its call returns, and leaves the charge.
    admission.end_call("r0", num_reply_tokens=0)
    assert admission.num_paused_sessions == 1
    assert admission.charged_kv_fractions() == [pytest.approx(0.9531)]


def test_resume_goes_longest_paused_first_and_runs_the_waiting_call():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, _OVER)
    _rebalance(admission, 0.0)  # g0/s19 and s20 stay paused, 9,139
    assert (
        admission.start_call(
            "waiting", session_id="g0/s20", group_id=0, num_prompt_tokens=500
        )
        is None
    )

    # Two releases free 979 tokens: 8,160 + 471 (s19, idle) + 500 (s20, running) = 9,131.
    admission.release_session("g0/s0", group_id=0)
    admission.release_session("g0/s1", group_id=0)

    assert _rebalance(admission, 10.0) == ["waiting"]
    assert admission.num_paused_sessions == 0
    assert admission.charged_kv_fractions() == [pytest.approx(0.9131)]


def test_a_generator_with_paused_sessions_takes_no_new_group():
    admission = _admission(_token_capacity(), _token_capacity())
    _idle_sessions(admission, _OVER, first_prompt_tokens=10)
    # Generator 1 holds a session of 9,300 tokens, fuller than generator 0 will be.
    _idle_sessions(admission, [9_300], group_id=1, first_prompt_tokens=10)
    _rebalance(admission, 0.0)  # generator 0: g0/s19 and s20 paused, 9,139

    # A 10-token group fits both (0.9149 and 0.931); generator 0 holds paused sessions.
    assert admission.place(2, num_sessions=1, validation=False) == 1


def test_paused_sessions_that_end_free_their_generator_for_a_group():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, _OVER, first_prompt_tokens=10)
    _rebalance(admission, 0.0)  # g0/s19 and s20 stay paused, 9,139
    assert admission.place(1, num_sessions=1, validation=False) is None

    # Both rollouts end while paused.
    admission.release_session("g0/s19", group_id=0)
    admission.release_session("g0/s20", group_id=0)
    _rebalance(admission, 1.0)

    assert admission.place(1, num_sessions=1, validation=False) == 0


def test_a_generator_with_only_paused_sessions_resumes_one_at_once():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, [9_700, 400])

    _rebalance(admission, 0.0)

    # Both pause to drain under 90%. Nothing unpaused is left, so g0/s0 resumes though it is
    # over 95% alone; g0/s1 then waits.
    assert admission.num_paused_sessions == 1
    assert (
        admission.start_call(
            "next", session_id="g0/s0", group_id=0, num_prompt_tokens=9_700
        )
        == 0
    )


def test_a_session_paused_past_the_bound_swaps_in_for_idle_sessions():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, _OVER)
    _rebalance(admission, 0.0)  # g0/s19 and s20 paused
    for session_id in ("g0/s19", "g0/s20"):  # their next calls wait
        assert (
            admission.start_call(
                session_id, session_id=session_id, group_id=0, num_prompt_tokens=480
            )
            is None
        )
    # s0-s4 at 550, s5-s18 at 480: 9,470. A paused session (480 running) doesn't fit under 9,500.
    unpaused = [f"g0/s{i}" for i in range(19)]
    _call_again(admission, unpaused[:5], num_tokens=550)
    _call_again(admission, unpaused[5:], num_tokens=480)
    for now in (500.0, 1000.0, 1500.0):
        assert _rebalance(admission, now) == []
        # Active, so not reclaimed.
        _call_again(admission, unpaused[:5], num_tokens=550)
        _call_again(admission, unpaused[5:], num_tokens=480)
    assert admission.num_paused_sessions == 2

    # Past 1,800 s each swaps in for the smallest idle session, never going over 9,500:
    # 9,470 - 480 (s5) + 480 (s19, running), then 9,470 - 480 (s6) + 480 (s20).
    assert _rebalance(admission, 1801.0) == ["g0/s19", "g0/s20"]

    assert admission.num_swaps == 2
    assert admission.charged_kv_fractions() == [pytest.approx(0.947)]
    assert (
        admission.start_call("s5", session_id="g0/s5", group_id=0, num_prompt_tokens=1)
        is None
    )


def test_a_session_idle_past_the_reclaim_time_holds_back_no_group():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, [900] * 10, first_prompt_tokens=10)
    for i in range(9):  # every session but g0/s9 runs again: 9,000 in all
        admission.start_call(
            f"again{i}", session_id=f"g0/s{i}", group_id=0, num_prompt_tokens=900
        )
    # 60 x 10 = 600: 9,000 + 600 > 9,500
    assert admission.place(1, num_sessions=60, validation=False) is None

    # Idle 601 s while a group waits (e.g. nobody released it): it leaves the charge, and the
    # group fits.
    _rebalance(admission, 601.0, groups_waiting=True)

    assert admission.charged_kv_fractions() == [pytest.approx(0.81)]
    assert admission.num_reclaimed_sessions == 1
    assert admission.place(1, num_sessions=60, validation=False) == 0
    # Once it calls again, it waits for room like any paused session: one pause, then one resume.
    assert (
        admission.start_call(
            "back", session_id="g0/s9", group_id=0, num_prompt_tokens=900
        )
        is None
    )
    assert admission.num_paused_sessions == 1
    assert admission.num_pauses == 1
    admission.release_groups([1])
    assert _rebalance(admission, 602.0) == ["back"]
    assert (admission.num_pauses, admission.num_resumes) == (1, 1)


def test_a_paused_session_that_stops_calling_is_reclaimed():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, _OVER, first_prompt_tokens=10)
    _rebalance(admission, 0.0)  # g0/s19 and s20 stay paused, 9,139
    # The unpaused sessions keep calling; s19 and s20 never call again.
    for now in (300.0, 601.0):
        _call_again(admission, [f"g0/s{i}" for i in range(19)], num_tokens=480)
        _rebalance(admission, now)

    assert admission.num_reclaimed_sessions == 2
    # Reclaimed sessions hold back no group.
    assert admission.place(1, num_sessions=1, validation=False) == 0
    # When s19 calls again, it keeps its place in the resume order: it has waited since its
    # pause at 0 s.
    assert (
        admission.start_call(
            "back", session_id="g0/s19", group_id=0, num_prompt_tokens=480
        )
        is None
    )
    assert admission.longest_pause_s() == 601.0


def test_a_cancelled_call_picked_to_pause_pauses_its_session():
    """A resumed call that `rebalance` picks to pause at its turn's end, then is cancelled
    before it runs, pauses its session as a returned call would."""
    admission = _admission(_token_capacity(num_blocks=1_000))
    _idle_sessions(admission, [400, 400, 210])
    _rebalance(admission, 0.0)  # 1,010 > 1,000: g0/s2 pauses, 800
    assert (
        admission.start_call(
            "s2", session_id="g0/s2", group_id=0, num_prompt_tokens=210
        )
        is None
    )
    # g0/s0's next prompt is compacted to 100: 500 + 210 fits, so s2 resumes.
    admission.start_call("s0", session_id="g0/s0", group_id=0, num_prompt_tokens=100)
    assert _rebalance(admission, 1.0) == ["s2"]
    admission.end_call("s0", num_reply_tokens=0)

    # All three run, 440 + 400 + 210 = 1,050: s2 is picked to pause when its call ends.
    admission.start_call("s0b", session_id="g0/s0", group_id=0, num_prompt_tokens=440)
    admission.start_call("s1", session_id="g0/s1", group_id=0, num_prompt_tokens=400)
    _rebalance(admission, 2.0)
    # s2's caller leaves before its call is sent.
    admission.cancel_call("s2")

    assert admission.num_paused_sessions == 1
    assert admission.charged_kv_fractions() == [pytest.approx(0.84)]


def test_a_cancelled_waiting_call_is_forgotten():
    admission = _admission(_token_capacity())
    _idle_sessions(admission, _OVER)
    _rebalance(admission, 0.0)
    admission.start_call(
        "waiting", session_id="g0/s20", group_id=0, num_prompt_tokens=480
    )

    admission.cancel_call("waiting")
    admission.release_session("g0/s0", group_id=0)
    admission.release_session("g0/s1", group_id=0)

    assert _rebalance(admission, 10.0) == []
    assert admission.num_paused_sessions == 0


@pytest.mark.parametrize(
    ("expected_session_tokens", "expect_pauses", "expected_placed"),
    [(0, True, None), (20_000, False, 34)],
)
def test_expected_session_tokens_prevents_pauses_on_growth(
    expected_session_tokens: int,
    expect_pauses: bool,
    expected_placed: int | None,
):
    """Placing groups with expected_session_tokens=20k avoids pauses when sessions grow to 20k;
    without the floor, growing the same placed groups triggers pauses."""
    capacity = KVCacheCapacity(
        num_blocks=10_488,
        attention_block_sizes=(2_176,),
        blocks_per_state=3,
        num_idle_states=1,
        num_running_states=3,
        dp_size=8,
    )
    admission = KVRoomAdmission.Config(
        credit_shared_prompt_prefix=True,
        expected_session_tokens=expected_session_tokens,
    ).build(capacities=[capacity])
    assert admission.place(0, num_sessions=16, validation=False) == 0
    admission.start_call(
        "g0/s0", session_id="g0/s0", group_id=0, num_prompt_tokens=6_500
    )
    placed = [0]
    for group_id in range(1, 100):
        if admission.place(group_id, num_sessions=16, validation=False) is None:
            break
        placed.append(group_id)
    if expected_placed is not None:
        assert len(placed) == expected_placed

    # First turn starts at 6,500 tokens (establishing each group's shared prompt), then grows
    # to 20,000 tokens on turn 2 and ends so idle pauses register immediately.
    for group_id in placed:
        for session_idx in range(16):
            if group_id == 0 and session_idx == 0:
                admission.end_call("g0/s0", num_reply_tokens=200)
            else:
                turn1 = f"g{group_id}/s{session_idx}/t1"
                admission.start_call(
                    turn1,
                    session_id=f"g{group_id}/s{session_idx}",
                    group_id=group_id,
                    num_prompt_tokens=6_500,
                )
                admission.end_call(turn1, num_reply_tokens=200)
            turn2 = f"g{group_id}/s{session_idx}/grow"
            admission.start_call(
                turn2,
                session_id=f"g{group_id}/s{session_idx}",
                group_id=group_id,
                num_prompt_tokens=20_000,
            )
            admission.end_call(turn2, num_reply_tokens=0)
    _rebalance(admission, 10.0)
    assert (admission.num_pauses > 0) is expect_pauses


def test_per_group_prefix_credit_uses_groups_own_first_prompt():
    """A 6,500-token group is credited floor(6500/2176) = 2 blocks per extra sibling, even when
    an earlier group had a 10,000-token first prompt."""
    capacity = KVCacheCapacity(
        num_blocks=10_000,
        attention_block_sizes=(2_176,),
        blocks_per_state=0,
        num_idle_states=0,
        num_running_states=0,
        dp_size=8,
    )
    admission = KVRoomAdmission.Config(credit_shared_prompt_prefix=True).build(
        capacities=[capacity]
    )
    assert admission.place(0, num_sessions=16, validation=False) == 0
    admission.start_call(
        "g0/s0", session_id="g0/s0", group_id=0, num_prompt_tokens=10_000
    )
    admission.end_call("g0/s0", num_reply_tokens=0)

    assert admission.place(1, num_sessions=16, validation=False) == 0
    for session_idx in range(16):
        admission.start_call(
            f"g1/s{session_idx}",
            session_id=f"g1/s{session_idx}",
            group_id=1,
            num_prompt_tokens=6_500,
        )
        admission.end_call(f"g1/s{session_idx}", num_reply_tokens=0)
    admission.release_groups([0])

    # Group 1 alone: 16 sessions x ceil(6500/2176)=3 blocks = 48 raw blocks, minus
    # (16 - 8) x floor(6500/2176)=2 = 16 credit => 32 net blocks.
    assert admission.charged_kv_fractions() == [pytest.approx(32 / 10_000)]


def test_prefix_credit_handles_mixed_prompt_lengths_monotonically():
    """Uncalled siblings use the group's own prompt once seen, and a shorter sibling never
    lowers its group's charge."""
    capacity = KVCacheCapacity(
        num_blocks=1_000,
        attention_block_sizes=(2_000,),
        blocks_per_state=0,
        num_idle_states=0,
        num_running_states=0,
        dp_size=8,
    )
    admission = KVRoomAdmission.Config(credit_shared_prompt_prefix=True).build(
        capacities=[capacity]
    )
    # Seed a short global mean (500 tok), then place a 16-session group with a 10,000-tok prompt.
    assert admission.place(0, num_sessions=1, validation=False) == 0
    admission.start_call("g0/s0", session_id="g0/s0", group_id=0, num_prompt_tokens=500)
    admission.end_call("g0/s0", num_reply_tokens=0)

    assert admission.place(1, num_sessions=16, validation=False) == 0
    admission.start_call(
        "g1/s0", session_id="g1/s0", group_id=1, num_prompt_tokens=10_000
    )
    admission.release_groups([0])
    # All 16 siblings (1 started + 15 uncalled) use 10k prompt (5 raw blocks, 5 shared):
    # 16 * 5 - (16 - 8) * 5 = 40 blocks (never drops to 0).
    assert admission.charged_kv_fractions() == [pytest.approx(40 / 1_000)]

    # Adding a shorter sibling (500 tok -> 1 raw block, 0 shared full blocks) must not shrink charge.
    admission2 = KVRoomAdmission.Config(credit_shared_prompt_prefix=True).build(
        capacities=[
            KVCacheCapacity(
                num_blocks=100,
                attention_block_sizes=(1_000,),
                blocks_per_state=0,
                num_idle_states=0,
                num_running_states=0,
                dp_size=1,
            )
        ]
    )
    assert admission2.place(0, num_sessions=2, validation=False) == 0
    admission2.start_call("s0", session_id="0/0", group_id=0, num_prompt_tokens=6_000)
    admission2.end_call("s0", num_reply_tokens=0)
    before_short = admission2.charged_kv_fractions()[0]
    admission2.start_call("s1", session_id="0/1", group_id=0, num_prompt_tokens=500)
    admission2.end_call("s1", num_reply_tokens=0)
    # s0: 6 blocks (6 shared), s1: 1 block (0 shared) => credit = min(6, 0) = 0 => 7 blocks total.
    assert admission2.charged_kv_fractions() == [pytest.approx(7 / 100)]
    assert admission2.charged_kv_fractions()[0] >= before_short


def test_pause_frees_exact_credited_charge_matching_charges():
    """Pausing siblings under credit_shared_prompt_prefix frees the exact delta _charges() reports."""
    capacity = KVCacheCapacity(
        num_blocks=100,
        attention_block_sizes=(10,),
        blocks_per_state=0,
        num_idle_states=0,
        num_running_states=0,
        dp_size=2,
    )
    admission = KVRoomAdmission.Config(credit_shared_prompt_prefix=True).build(
        capacities=[capacity]
    )
    assert admission.place(0, num_sessions=10, validation=False) == 0
    # 10 sessions, 40-tok first prompt (4 shared blocks), grown to 140 tok (14 raw blocks each).
    # Raw = 140, credit = (10 - 2) * 4 = 32 => net = 108 (> 100 pause threshold).
    # Each paused idle sibling frees 14 - 4 = 10 blocks; pausing 2 drains 108 -> 88 (<= 90).
    for session_idx in range(10):
        admission.start_call(
            f"init{session_idx}",
            session_id=f"g0/s{session_idx}",
            group_id=0,
            num_prompt_tokens=40,
        )
        admission.end_call(f"init{session_idx}", num_reply_tokens=100)
    assert admission.charged_kv_fractions() == [pytest.approx(1.08)]

    _rebalance(admission, 0.0)
    assert admission.num_paused_sessions == 2
    assert admission.charged_kv_fractions() == [pytest.approx(0.88)]


def test_cpu_offload_blocks_expand_idle_capacity_while_gpu_caps_running():
    """Idle sessions spill into num_cpu_blocks while real running tokens stay capped by GPU
    num_blocks (uncalled sessions reserve running blocks; expected_session_tokens does not
    inflate GPU running blocks)."""
    capacity = KVCacheCapacity(
        num_blocks=100,
        num_cpu_blocks=100,
        attention_block_sizes=(10,),
        blocks_per_state=0,
        num_idle_states=0,
        num_running_states=0,
    )
    admission = KVRoomAdmission.Config(expected_session_tokens=200).build(
        capacities=[capacity]
    )
    # 6 running sessions at 30 real tokens (3 blocks each = 18 GPU running blocks) with floor=200
    # (20 total blocks each = 120 / 200 = 0.60 total): must not pause or flag for turn-end pause.
    assert admission.place(0, num_sessions=6, validation=False) == 0
    for session_idx in range(6):
        admission.start_call(
            f"floor{session_idx}",
            session_id=f"g0/s{session_idx}",
            group_id=0,
            num_prompt_tokens=30,
        )
    _rebalance(admission, 0.0)
    for session_idx in range(6):
        admission.end_call(f"floor{session_idx}", num_reply_tokens=0)
    assert admission.num_pauses == 0

    # Uncalled sessions reserve GPU running blocks: 90 running GPU blocks refuse a 9-session group.
    admission_gpu = KVRoomAdmission.Config().build(capacities=[capacity])
    assert admission_gpu.place(0, num_sessions=9, validation=False) == 0
    for session_idx in range(9):
        admission_gpu.start_call(
            f"r{session_idx}",
            session_id=f"g0/s{session_idx}",
            group_id=0,
            num_prompt_tokens=100,
        )
    assert admission_gpu.place(1, num_sessions=9, validation=False) is None

    # 15 idle sessions (150 / 200 = 0.75) fit without pausing; 11 running (110 / 100 GPU)
    # pause exactly 2 running sessions across repeated rebalance ticks while calls stay active.
    admission_mix = KVRoomAdmission.Config().build(capacities=[capacity])
    assert admission_mix.place(0, num_sessions=15, validation=False) == 0
    for session_idx in range(15):
        admission_mix.start_call(
            f"i{session_idx}",
            session_id=f"g0/s{session_idx}",
            group_id=0,
            num_prompt_tokens=100,
        )
        admission_mix.end_call(f"i{session_idx}", num_reply_tokens=0)
    _rebalance(admission_mix, 0.0)
    assert admission_mix.num_pauses == 0
    assert admission_mix.charged_kv_fractions() == [pytest.approx(0.75)]
    assert admission_mix.place(1, num_sessions=3, validation=False) == 0

    admission_mix.release_groups([1])
    for session_idx in range(11):
        admission_mix.start_call(
            f"run{session_idx}",
            session_id=f"g0/s{session_idx}",
            group_id=0,
            num_prompt_tokens=100,
        )
    # Tick 1 flags 2 running sessions for turn-end pause; tick 2 while still running must not
    # crash (turn-end projection) and must not flag additional sessions.
    _rebalance(admission_mix, 1.0)
    _rebalance(admission_mix, 2.0)
    for session_idx in range(11):
        admission_mix.end_call(f"run{session_idx}", num_reply_tokens=0)
    assert admission_mix.num_paused_sessions == 2


def test_resume_uses_credited_charge_when_raw_charge_would_not_fit():
    """A paused sibling whose credited charge fits under 95% resumes even when its raw charge
    would exceed 95%."""
    capacity = KVCacheCapacity(
        num_blocks=100,
        attention_block_sizes=(10,),
        blocks_per_state=0,
        num_idle_states=0,
        num_running_states=0,
        dp_size=2,
    )
    admission = KVRoomAdmission.Config(credit_shared_prompt_prefix=True).build(
        capacities=[capacity]
    )
    assert admission.place(0, num_sessions=10, validation=False) == 0
    # 10 sessions, 40-tok first prompt (4 shared blocks), grown to 140 tok with 0-tok replies
    # (so mean_reply = 0): 14 raw / 10 net blocks each. Total 140 - 32 = 108 (>100): g0/s0 and
    # g0/s1 pause -> 88.
    for session_idx in range(10):
        admission.start_call(
            f"t1_{session_idx}",
            session_id=f"g0/s{session_idx}",
            group_id=0,
            num_prompt_tokens=40,
        )
        admission.end_call(f"t1_{session_idx}", num_reply_tokens=0)
        admission.start_call(
            f"t2_{session_idx}",
            session_id=f"g0/s{session_idx}",
            group_id=0,
            num_prompt_tokens=140,
        )
        admission.end_call(f"t2_{session_idx}", num_reply_tokens=0)
    _rebalance(admission, 0.0)
    assert admission.num_paused_sessions == 2
    assert (
        admission.start_call(
            "parked", session_id="g0/s0", group_id=0, num_prompt_tokens=140
        )
        is None
    )
    # Trim unpaused g0/s2 from 140 to 110 tokens: charge drops 88 -> 85.
    # Resuming g0/s0 adds 10 net blocks (85 + 10 = 95 <= 95); raw would be 85 + 14 = 99 > 95.
    admission.start_call("trim", session_id="g0/s2", group_id=0, num_prompt_tokens=110)
    admission.end_call("trim", num_reply_tokens=0)
    assert _rebalance(admission, 1.0) == ["parked"]


def test_rebalance_charge_matches_charges_under_growth_pauses_and_resumes():
    """Fuzz mixed-length groups growing past 100% with prefix credit and CPU offload:
    rebalance exercises pauses, turn-end projections, and resumes with zero charge drift.
    """
    import random

    rng = random.Random(2026)
    total_pauses = 0
    total_resumes = 0
    for num_cpu_blocks in (0, 200):
        capacity = KVCacheCapacity(
            num_blocks=200,
            num_cpu_blocks=num_cpu_blocks,
            attention_block_sizes=(20,),
            blocks_per_state=2,
            num_idle_states=1,
            num_running_states=3,
            dp_size=2,
        )
        for trial in range(40):
            admission = KVRoomAdmission.Config(
                credit_shared_prompt_prefix=True,
                expected_session_tokens=rng.choice([0, 100]),
            ).build(capacities=[capacity])
            placed_groups: list[int] = []
            for group_id in range(6):
                if (
                    admission.place(
                        group_id, num_sessions=rng.randint(3, 6), validation=False
                    )
                    is None
                ):
                    break
                placed_groups.append(group_id)
                admission.start_call(
                    f"t{trial}g{group_id}s0",
                    session_id=f"{group_id}/0",
                    group_id=group_id,
                    num_prompt_tokens=rng.randint(20, 80),
                )
            # Grow sessions past 100% across multiple ticks, pausing, continuing running turns,
            # then releasing groups to trigger resumes.
            clock = 0.0
            for round_idx in range(4):
                for group_id in placed_groups:
                    group = admission._groups.get(group_id)
                    if group is None:
                        continue
                    for session_idx in range(group.num_sessions):
                        session_id = f"{group_id}/{session_idx}"
                        existing = group.sessions.get(session_id)
                        if (
                            existing is not None
                            and existing.parked_request_id is not None
                        ):
                            continue
                        if existing is not None and existing.running_request_ids:
                            if rng.random() < 0.5:
                                req_id = next(iter(existing.running_request_ids))
                                admission.end_call(
                                    req_id, num_reply_tokens=rng.randint(10, 80)
                                )
                            continue
                        prompt_tokens = rng.randint(40, 220) * (round_idx + 1)
                        req_id = f"t{trial}r{round_idx}g{group_id}s{session_idx}"
                        admission.start_call(
                            req_id,
                            session_id=session_id,
                            group_id=group_id,
                            num_prompt_tokens=prompt_tokens,
                        )
                        if rng.random() < 0.5 and req_id in admission._calls:
                            admission.end_call(
                                req_id, num_reply_tokens=rng.randint(0, 60)
                            )
                clock += 1.0
                sessions = [
                    (group, session)
                    for group in admission._groups.values()
                    for session in group.sessions.values()
                ]
                for _, session in sessions:
                    if not session.running_request_ids and session.idle_since is None:
                        session.idle_since = clock
                admission._clock = clock
                before = admission._charges()[0]
                after_pause = admission._pause(0, sessions, before, groups_waiting=True)
                assert after_pause == admission._charges()[0]
                admission._resume(0, sessions, after_pause)
                # Release one group mid-trial to force resumes.
                if round_idx == 2 and len(placed_groups) > 1:
                    admission.release_groups([placed_groups.pop()])
            total_pauses += admission.num_pauses
            total_resumes += admission.num_resumes
    assert total_pauses > 50
    assert total_resumes > 10
