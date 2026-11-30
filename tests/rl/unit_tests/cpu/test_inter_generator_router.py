# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import logging

import pytest

from torchtitan.rl.actors.system import ServiceHandle
from torchtitan.rl.generator.engine import KVCacheCapacity
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.routing import inter_generator
from torchtitan.rl.routing.admission import KVRoomAdmission
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.routing.strategies import (
    LeastLoadedRoutingStrategy,
    RoundRobinRoutingStrategy,
    StickySessionRoutingStrategy,
)


class _Endpoint:
    def __init__(self, *, wait: bool = False, raises: bool = False, value=None):
        self.raises = raises
        self.value = value
        self.calls = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        if not wait:
            self.release.set()

    async def call_one(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        self.started.set()
        await self.release.wait()
        if self.raises:
            raise RuntimeError("endpoint failed")
        return self.value

    async def call(self, *args, **kwargs):
        return await self.call_one(*args, **kwargs)


class _Actor:
    """A single-rank generator mesh fake."""

    def __init__(
        self,
        name: str,
        *,
        wait_prefetch: bool = False,
        wait_pull: bool = False,
        raises_prefetch: bool = False,
        raises_pull: bool = False,
    ):
        self.name = name
        self.prefetch_model_state_dict = _Endpoint(
            wait=wait_prefetch, raises=raises_prefetch
        )
        self.load_model_state_dict = _Endpoint(wait=wait_pull, raises=raises_pull)
        self.release_sessions = _Endpoint()
        self.start_engine_loop = _Endpoint()
        self.release_groups = _Endpoint()
        self.close = _Endpoint()
        # 100 blocks of 10 tokens, no GDN states: a 900-token call fills it.
        self.kv_cache_capacity = _Endpoint(
            value=KVCacheCapacity(
                num_blocks=100,
                attention_block_sizes=(10,),
                blocks_per_state=0,
                num_idle_states=0,
                num_running_states=0,
            )
        )


def _router(actors, *, strategy=None, hot_swap=False) -> InterGeneratorRouter:
    return InterGeneratorRouter(
        InterGeneratorRouter.Config(
            strategy=strategy or LeastLoadedRoutingStrategy.Config(),
            hot_swap=hot_swap,
        ),
        generators=[ServiceHandle(all_ranks=actor, rank0=actor) for actor in actors],
    )


def _reserve(router, request_id: str, **kwargs):
    """`reserve` from a test outside an event loop; return the reserved generator's handle."""
    index = asyncio.run(router.reserve(request_id, **kwargs))
    return router.rank0_generators()[index]


async def _route_in_loop(router, *, session_id: str | None = None) -> str:
    """Route one generate call that finishes at once; return its generator's name."""
    index = await router.reserve(
        "probe", routing_session_id=session_id, group_id=0, num_prompt_tokens=0
    )
    router.release_reservation("probe", num_reply_tokens=0)
    return router.rank0_generators()[index].name


def _route(router, *, session_id: str | None = None) -> str:
    """`_route_in_loop` from a test outside an event loop."""
    return asyncio.run(_route_in_loop(router, session_id=session_id))


def test_reserve_replies_with_an_index_so_calls_ship_no_actor_handle():
    """A call gets an index into the `rank0_generators()` list its caller keeps: a reply that carried a
    handle would build a new handle in the caller on every call (see `reserve`)."""
    actors = [_Actor("gen0"), _Actor("gen1")]
    router = _router(actors)

    indices = [
        asyncio.run(
            router.reserve(
                f"r{i}", routing_session_id=None, group_id=0, num_prompt_tokens=1
            )
        )
        for i in range(2)
    ]

    assert [type(index) for index in indices] == [int, int]
    assert [router.rank0_generators()[index] for index in indices] == actors


def test_least_loaded_routes_to_lowest_reserved_load():
    router = _router([_Actor("gen0"), _Actor("gen1")])
    assert (
        _reserve(
            router, "r0", routing_session_id=None, group_id=0, num_prompt_tokens=0
        ).name
        == "gen0"
    )
    assert (
        _reserve(
            router, "r1", routing_session_id=None, group_id=0, num_prompt_tokens=0
        ).name
        == "gen1"
    )

    # Releasing r1 frees gen1, the generator it reserved.
    router.release_reservation("r1", num_reply_tokens=0)
    assert [h.reserved_load for h in router._generators] == [1, 0]
    # The tie-break alone would pick gen0 (least recently chosen); load picks idle gen1.
    assert (
        _reserve(
            router, "r2", routing_session_id=None, group_id=0, num_prompt_tokens=0
        ).name
        == "gen1"
    )

    router.release_reservation("r0", num_reply_tokens=0)
    router.release_reservation("r2", num_reply_tokens=0)
    assert [h.reserved_load for h in router._generators] == [0, 0]


def test_least_loaded_tie_break_spreads_over_a_changing_candidate_set():
    router = _router([_Actor(f"gen{i}") for i in range(4)])

    # gen1 drains for a model state dict load on every other request, so the candidate
    # set alternates between four and three generators. Each call finishes
    # before the next starts, so the survivors are always tied at zero load
    # and only the tie-break decides.
    chosen = []
    for i in range(12):
        router._generators[1].draining = i % 2 == 1
        chosen.append(_route(router))

    assert [chosen.count(f"gen{i}") for i in range(4)] == [3, 3, 3, 3]


def test_round_robin_cycles_through_generators():
    actors = [_Actor("gen0"), _Actor("gen1"), _Actor("gen2")]
    router = _router(actors, strategy=RoundRobinRoutingStrategy.Config())

    # Cycles through all three in order, then wraps back to the first.
    assert [_route(router) for _ in range(4)] == ["gen0", "gen1", "gen2", "gen0"]


def test_round_robin_skips_draining_generators():
    actors = [_Actor("gen0"), _Actor("gen1")]
    router = _router(actors, strategy=RoundRobinRoutingStrategy.Config())
    router._generators[0].draining = True

    assert [_route(router) for _ in range(2)] == ["gen1", "gen1"]


def test_sticky_session_reuses_generator_for_same_session():
    actors = [_Actor("gen0"), _Actor("gen1")]
    router = _router(
        actors, strategy=StickySessionRoutingStrategy.Config(repin_load_ratio=None)
    )

    assert (
        _reserve(
            router, "r0", routing_session_id="s0", group_id=0, num_prompt_tokens=0
        ).name
        == "gen0"
    )
    # gen0 is busier than idle gen1, yet s0's next call stays on gen0.
    assert (
        _reserve(
            router, "r1", routing_session_id="s0", group_id=0, num_prompt_tokens=0
        ).name
        == "gen0"
    )


def test_sticky_session_spreads_new_sessions_started_on_idle_generators():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )

    # Each call finishes before the next one starts, so the least-loaded
    # fallback sees both generators idle when it places either session. The
    # pin is permanent, so the two sessions must not land on one generator.
    first = _route(router, session_id="s0")
    second = _route(router, session_id="s1")
    assert {first, second} == {"gen0", "gen1"}


def test_sticky_session_stays_on_its_draining_generator():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )

    assert _route(router, session_id="s0") == "gen0"

    # gen0 drains for a model state dict load, with 3 turns held back vs 0 on gen1:
    # overloaded by the default 1.5x ratio, yet s0's next turn still goes to gen0.
    router._generators[0].draining = True
    router._generators[0].reserved_load = 3
    assert _route(router, session_id="s0") == "gen0"

    # s0 is still pinned to gen0 after the drain.
    router._generators[0].draining = False
    router._generators[0].reserved_load = 0
    assert _route(router, session_id="s0") == "gen0"


def test_new_sessions_spread_over_generators_that_all_drain():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )
    for h in router._generators:
        h.draining = True

    # Every generator drains, so new sessions go to them anyway, spread by load.
    chosen = [
        _reserve(
            router, f"r{i}", routing_session_id=f"s{i}", group_id=0, num_prompt_tokens=0
        ).name
        for i in range(4)
    ]
    assert sorted(chosen) == ["gen0", "gen0", "gen1", "gen1"]


def test_sticky_session_repins_off_an_overloaded_generator():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )

    assert _route(router, session_id="s0") == "gen0"

    # gen0 piles up 3 in-flight calls vs 0 on gen1: 3 > default ratio 1.5 * mean load 1.5.
    router._generators[0].reserved_load = 3
    assert _route(router, session_id="s0") == "gen1"

    # The move is a re-pin: s0 stays on gen1 once gen0 recovers.
    router._generators[0].reserved_load = 0
    assert _route(router, session_id="s0") == "gen1"


def test_sticky_session_can_use_round_robin_for_new_sessions():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")],
        strategy=StickySessionRoutingStrategy.Config(
            fallback_strategy=RoundRobinRoutingStrategy.Config()
        ),
    )

    assert _route(router, session_id="s0") == "gen0"
    assert _route(router, session_id="s1") == "gen1"
    assert _route(router, session_id="s0") == "gen0"
    assert _route(router, session_id="s2") == "gen0"


def test_sticky_session_without_session_id_uses_fallback_without_affinity():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")],
        strategy=StickySessionRoutingStrategy.Config(
            fallback_strategy=RoundRobinRoutingStrategy.Config()
        ),
    )

    assert [_route(router) for _ in range(3)] == ["gen0", "gen1", "gen0"]


def test_sticky_session_respects_max_sessions():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")],
        # No repinning, which would also move s0 off its busy generator.
        strategy=StickySessionRoutingStrategy.Config(
            max_sessions=1, repin_load_ratio=None
        ),
    )

    assert (
        _reserve(
            router, "r0", routing_session_id="s0", group_id=0, num_prompt_tokens=0
        ).name
        == "gen0"
    )
    # s0 is pinned to gen0 and still in flight, so the least-loaded fallback
    # assigns the new s1 session to gen1. Since max_sessions=1, s1 evicts s0.
    assert _route(router, session_id="s1") == "gen1"
    # Evicted, s0 is a new session: least-loaded picks idle gen1 over busy gen0.
    assert _route(router, session_id="s0") == "gen1"


def test_release_session_unpins_it_and_frees_its_kv_on_its_generator():
    actors = [_Actor("gen0"), _Actor("gen1")]
    # No repinning, which would also move s0 off its busy generator.
    router = _router(
        actors, strategy=StickySessionRoutingStrategy.Config(repin_load_ratio=None)
    )
    assert (
        _reserve(
            router, "r0", routing_session_id="s0", group_id=0, num_prompt_tokens=0
        ).name
        == "gen0"
    )

    asyncio.run(router.release_session("s0", group_id=0))

    assert actors[0].release_sessions.calls == [((["s0"],), {})]
    assert actors[1].release_sessions.calls == []
    # Unpinned, s0 is a new session: least-loaded picks idle gen1 over busy gen0.
    assert _route(router, session_id="s0") == "gen1"


def test_sticky_session_rejects_non_positive_max_sessions():
    with pytest.raises(ValueError, match="max_sessions must be positive"):
        StickySessionRoutingStrategy.Config(max_sessions=0).build()


def test_sticky_session_rejects_repin_load_ratio_at_most_one():
    with pytest.raises(ValueError, match="repin_load_ratio must be > 1"):
        StickySessionRoutingStrategy.Config(repin_load_ratio=1.0)


def test_drain_marks_generator_draining_for_its_load():
    async def _run():
        actors = [_Actor("gen0", wait_pull=True), _Actor("gen1")]
        router = _router(actors)

        pull_task = asyncio.create_task(router.pull_model_state_dict(1))
        await asyncio.wait_for(
            actors[0].load_model_state_dict.started.wait(), timeout=1.0
        )
        # gen1's pull doesn't wait for gen0's.
        await asyncio.wait_for(
            actors[1].load_model_state_dict.started.wait(), timeout=1.0
        )
        assert [h.draining for h in router._generators] == [True, False]
        # Even when gen1 is busier, an unpinned call skips the draining gen0.
        router._generators[1].reserved_load = 2
        assert await _route_in_loop(router) == "gen1"

        actors[0].load_model_state_dict.release.set()
        await pull_task
        assert [h.draining for h in router._generators] == [False, False]

    asyncio.run(_run())


def test_hot_swap_keeps_generators_serving_during_pull():
    async def _run():
        actor = _Actor("gen0", wait_pull=True)
        router = _router([actor], hot_swap=True)

        pull_task = asyncio.create_task(router.pull_model_state_dict(3))
        await actor.load_model_state_dict.started.wait()

        # Hot swap does not drain the generator, so it keeps serving.
        assert not router._generators[0].draining

        actor.load_model_state_dict.release.set()
        await pull_task
        assert actor.load_model_state_dict.calls == [((3,), {"drain": False})]

    asyncio.run(_run())


def test_prefetch_keeps_generator_serving_before_drain():
    async def _run():
        actor = _Actor("gen0", wait_prefetch=True)
        router = _router([actor])

        pull_task = asyncio.create_task(router.pull_model_state_dict(3))
        await actor.prefetch_model_state_dict.started.wait()

        assert not router._generators[0].draining
        assert actor.load_model_state_dict.calls == []

        actor.prefetch_model_state_dict.release.set()
        await pull_task
        assert actor.prefetch_model_state_dict.calls == [((), {})]

    asyncio.run(_run())


def test_drain_clears_draining_on_pull_failure():
    async def _run():
        actor = _Actor("gen0", raises_pull=True)
        router = _router([actor])

        with pytest.raises(
            RuntimeError, match=r"Generators \[0\] failed to load policy version 1"
        ):
            await router.pull_model_state_dict(1)

        assert not router._generators[0].draining

    asyncio.run(_run())


def test_pull_model_state_dict_pulls_every_generator():
    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        router = _router(actors)

        await router.pull_model_state_dict(7)

        assert all(len(actor.prefetch_model_state_dict.calls) == 1 for actor in actors)
        assert [actor.load_model_state_dict.calls for actor in actors] == [
            [((7,), {"drain": True})],
            [((7,), {"drain": True})],
        ]

    asyncio.run(_run())


class _StreamEndpoint:
    """An endpoint whose ``stream()`` yields one reply per rank, in arrival order."""

    def __init__(self, *replies):
        self.replies = replies

    def stream(self):
        return (reply() for reply in self.replies)


def test_wait_engine_loop_raises_when_one_rank_crashes_while_its_peer_hangs():
    async def _run():
        peer_blocked = asyncio.Event()

        async def crashed():
            raise RuntimeError("engine loop crashed")

        async def blocked():
            # A TP peer of the crashed rank stays in a collective and never replies.
            await peer_blocked.wait()

        crashing, healthy = _Actor("gen0"), _Actor("gen1")
        crashing.wait_engine_loop = _StreamEndpoint(crashed, blocked)
        healthy.wait_engine_loop = _StreamEndpoint(blocked)
        router = _router([crashing, healthy])

        with pytest.raises(RuntimeError, match="engine loop crashed"):
            await asyncio.wait_for(router.wait_engine_loop(), timeout=5)

    asyncio.run(_run())


def test_wait_engine_loop_returns_once_every_rank_exits():
    async def _run():
        async def exited():
            return None

        actors = [_Actor("gen0"), _Actor("gen1")]
        for actor in actors:
            actor.wait_engine_loop = _StreamEndpoint(exited, exited)
        router = _router(actors)

        await asyncio.wait_for(router.wait_engine_loop(), timeout=5)

    asyncio.run(_run())


def test_pull_logs_and_names_every_generator_whose_pull_fails(caplog):
    async def _run():
        actors = [
            _Actor("gen0", raises_pull=True),
            _Actor("gen1", raises_prefetch=True),
            _Actor("gen2"),
        ]
        router = _router(actors)

        with pytest.raises(
            RuntimeError, match=r"Generators \[0, 1\] failed to load policy version 4"
        ) as excinfo:
            await asyncio.wait_for(router.pull_model_state_dict(4), timeout=5.0)

        assert str(excinfo.value.__cause__) == "endpoint failed"
        assert actors[2].load_model_state_dict.calls == [((4,), {"drain": True})]
        assert [h.draining for h in router._generators] == [False, False, False]

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())
    assert sorted(record.getMessage() for record in caplog.records) == [
        "Generator 0 failed to load policy version 4",
        "Generator 1 failed to load policy version 4",
    ]


def test_pull_logs_a_failure_while_a_slow_generator_still_loads(caplog):
    async def _run():
        actors = [_Actor("gen0", raises_prefetch=True), _Actor("gen1", wait_pull=True)]
        router = _router(actors)
        pull = asyncio.create_task(router.pull_model_state_dict(4))
        await actors[1].load_model_state_dict.started.wait()

        assert [record.getMessage() for record in caplog.records] == [
            "Generator 0 failed to load policy version 4"
        ]

        actors[1].load_model_state_dict.release.set()
        with pytest.raises(RuntimeError, match=r"Generators \[0\]"):
            await asyncio.wait_for(pull, timeout=5.0)

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())


def _admission_router(actors) -> InterGeneratorRouter:
    """A router with admission over `actors`; call `start_engine_loop` in the test's event loop."""
    return InterGeneratorRouter(
        InterGeneratorRouter.Config(admission=KVRoomAdmission.Config()),
        generators=[ServiceHandle(all_ranks=actor, rank0=actor) for actor in actors],
    )


def test_admission_holds_groups_in_order_validation_first(monkeypatch):
    monkeypatch.setattr(inter_generator, "_ADMISSION_RETRY_S", 0.001)
    router = _admission_router([_Actor("gen0")])

    async def acquire(group_id: int, *, validation: bool) -> asyncio.Task:
        # Waiters retry on a timer, not an event, so each gets a moment to reach its wait.
        task = asyncio.create_task(
            router.acquire_group(group_id, num_sessions=1, validation=validation)
        )
        await asyncio.sleep(0.01)
        return task

    async def run() -> None:
        await router.start_engine_loop()
        # An empty generator takes a group; its 900-token call fills the generator.
        await router.acquire_group(0, num_sessions=1, validation=False)
        await router.reserve(
            "r0", routing_session_id="0/0", group_id=0, num_prompt_tokens=900
        )
        # Training groups go by lowest id: group 1 arrives after group 3 and goes first.
        later = await acquire(3, validation=False)
        training = await acquire(1, validation=False)
        released = await acquire(2, validation=False)
        validation = await acquire(-1, validation=True)
        assert not any(task.done() for task in (later, training, released, validation))

        await router.release_groups([2])

        # Room frees: validation goes first, and training waits behind it.
        await router.release_groups([0])
        await asyncio.wait_for(validation, timeout=1)
        assert not training.done()
        await router.release_groups([-1])
        await asyncio.wait_for(training, timeout=1)
        # Group 3 doesn't fit next to group 1, which has not called: 90 + 90 blocks > 95.
        assert not later.done()
        await router.release_groups([1])
        await asyncio.wait_for(later, timeout=1)

        # The released waiter returns unplaced: its calls raise.
        await asyncio.wait_for(released, timeout=1)
        with pytest.raises(ValueError, match="group 2"):
            await router.reserve(
                "r2", routing_session_id="2/0", group_id=2, num_prompt_tokens=1
            )
        assert router._waiting_groups == {}
        await router.close_generators()

    asyncio.run(run())


def test_admission_routes_calls_to_the_placed_generator():
    actors = [_Actor("gen0"), _Actor("gen1")]
    router = _admission_router(actors)

    async def run() -> None:
        await router.start_engine_loop()
        await router.acquire_group(0, num_sessions=1, validation=False)
        await router.acquire_group(1, num_sessions=1, validation=False)

        # Every call goes to its group's generator, even while it drains.
        router._generators[1].draining = True
        for request_id in ("r0", "r1"):
            index = await router.reserve(
                request_id, routing_session_id="1/0", group_id=1, num_prompt_tokens=100
            )
            assert router.rank0_generators()[index].name == "gen1"
        assert [h.reserved_load for h in router._generators] == [0, 2]
        router.release_reservation("r0", num_reply_tokens=50)
        router.release_reservation("r1", num_reply_tokens=50)
        assert [h.reserved_load for h in router._generators] == [0, 0]

        # The strategy never pinned the session, so its release goes to the placed generator.
        await router.release_session("1/0", group_id=1)
        assert actors[0].release_sessions.calls == []
        assert actors[1].release_sessions.calls == [((["1/0"],), {})]

        keys = m.MetricsProcessor._aggregate_metrics(router.admission_metrics())
        assert keys["admission/groups_waiting"] == 0
        # gen0's group has not called: 1 x ceil((100 + 50) / 10) = 15 of 100 blocks.
        assert keys["admission/charged_kv_fraction/max"] == pytest.approx(0.15)
        assert keys["admission/charged_kv_fraction/not_called/max"] == pytest.approx(
            0.15
        )
        assert keys["admission/charged_kv_fraction/running/max"] == 0.0
        # gen1's only session was released: the mean over the 2 generators is half of gen0's.
        assert keys["admission/charged_kv_fraction/mean"] == pytest.approx(0.075)
        # No GDN state pool of its own (no states at all here), so no state gauge.
        assert "admission/charged_state_fraction/max" not in keys
        await router.close_generators()

    asyncio.run(run())


def test_admission_reports_the_state_pool_of_the_generators_that_have_one():
    actors = [_Actor("gen0"), _Actor("gen1")]
    # gen1 keeps its GDN states in a pool of their own: 10 slots, 3 per running session.
    actors[1].kv_cache_capacity = _Endpoint(
        value=KVCacheCapacity(
            num_blocks=100,
            attention_block_sizes=(10,),
            blocks_per_state=0,
            num_idle_states=1,
            num_running_states=3,
            num_state_slots=10,
        )
    )
    router = _admission_router(actors)

    async def run() -> None:
        await router.start_engine_loop()
        await router.acquire_group(0, num_sessions=1, validation=False)
        await router.acquire_group(1, num_sessions=1, validation=False)

        keys = m.MetricsProcessor._aggregate_metrics(router.admission_metrics())
        # Group 1 is on gen1 and has not called: 3 of its 10 state slots. gen0 has no state pool.
        assert keys["admission/charged_state_fraction/max"] == pytest.approx(0.3)
        # No call has a prompt yet, so neither group charges blocks.
        assert keys["admission/charged_kv_fraction/max"] == 0.0
        await router.close_generators()

    asyncio.run(run())


def _token_actor(name: str) -> _Actor:
    """A generator of 10,000 KV tokens (page size 1), no GDN states."""
    actor = _Actor(name)
    actor.kv_cache_capacity = _Endpoint(
        value=KVCacheCapacity(
            num_blocks=10_000,
            attention_block_sizes=(1,),
            blocks_per_state=0,
            num_idle_states=0,
            num_running_states=0,
        )
    )
    return actor


async def _router_over_its_kv_cache() -> InterGeneratorRouter:
    """One generator holding 21 idle sessions of 490 - i tokens, 10,080 of its 10,000. A tick
    pauses g0/s20, s19 and s18 (8,667 tokens left), then resumes g0/s18 (9,139); g0/s19 and
    g0/s20 stay paused."""
    router = _admission_router([_token_actor("gen0")])
    await router.start_engine_loop()
    await router.acquire_group(0, num_sessions=21, validation=False)
    for i in range(21):
        await router.reserve(
            f"r{i}",
            routing_session_id=f"g0/s{i}",
            group_id=0,
            num_prompt_tokens=490 - i,
        )
        router.release_reservation(f"r{i}", num_reply_tokens=0)
    router._admission_tick()
    assert router._admission.num_paused_sessions == 2
    return router


async def _parked_call(router: InterGeneratorRouter, *, num_prompt_tokens: int = 480):
    """g0/s20's next call: it waits in `reserve`, since g0/s20 is paused."""
    call = asyncio.create_task(
        router.reserve(
            "next",
            routing_session_id="g0/s20",
            group_id=0,
            num_prompt_tokens=num_prompt_tokens,
        )
    )
    await asyncio.sleep(0)
    assert not call.done()
    return call


def _release_two_sessions(router: InterGeneratorRouter) -> None:
    """Admission alone forgets g0/s0 and g0/s1 (979 tokens), without a tick."""
    router._admission.release_session("g0/s0", group_id=0)
    router._admission.release_session("g0/s1", group_id=0)


def test_a_paused_sessions_call_waits_until_the_session_resumes():
    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)

        # Two rollouts end: the paused sessions fit again, and the waiting call runs.
        await router.release_session("g0/s0", group_id=0)
        await router.release_session("g0/s1", group_id=0)

        index = await asyncio.wait_for(call, timeout=5)
        assert router.rank0_generators()[index].name == "gen0"
        await router.close_generators()

    asyncio.run(run())


def test_cancel_reserve_drops_a_waiting_call():
    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)

        router.cancel_reserve("next")
        router.cancel_reserve("unknown")  # ignored
        router.release_reservation("unknown", num_reply_tokens=0)  # ignored

        with pytest.raises(asyncio.CancelledError):
            await call
        await router.release_session("g0/s0", group_id=0)
        await router.release_session("g0/s1", group_id=0)
        # The session resumes idle: no call was left to run, and nothing is reserved.
        assert router._reservations == {}
        assert router._generators[0].reserved_load == 0
        await router.close_generators()

    asyncio.run(run())


def test_cancel_reserve_after_the_resume_leaves_no_reservation():
    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)

        # The resume and the cancel land before the waiting call wakes up.
        _release_two_sessions(router)
        router._admission_tick()
        router.cancel_reserve("next")

        with pytest.raises(asyncio.CancelledError):
            await call
        assert router._reservations == {}
        # g0/s20 is uncharged as a running call and stays resumed idle, at its last prompt:
        # 9,139 - 979 + 471 + 480 = 9,111.
        assert router._admission.charged_kv_fractions() == [pytest.approx(0.9111)]
        await router.close_generators()

    asyncio.run(run())


@pytest.mark.parametrize("release", ["session", "group"])
def test_releasing_a_paused_session_fails_its_waiting_call(release: str):
    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)

        if release == "session":
            await router.release_session("g0/s20", group_id=0)
        else:
            await router.release_groups([0])

        with pytest.raises(RuntimeError, match="released while call 'next' waited"):
            await asyncio.wait_for(call, timeout=5)
        assert router._parked_calls == {}
        await router.close_generators()

    asyncio.run(run())


def test_cancel_reserve_after_reserve_returned_releases_its_reservation():
    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)
        _release_two_sessions(router)
        router._admission_tick()
        # `reserve` returned to Monarch, but its caller was cancelled before the reply arrived.
        await asyncio.wait_for(call, timeout=5)

        router.cancel_reserve("next")

        assert router._reservations == {}
        assert router._generators[0].reserved_load == 0
        # Its call is over: admission charges no running call.
        assert router._admission._calls == {}
        await router.close_generators()

    asyncio.run(run())


def test_a_cancel_before_a_resume_leaves_the_session_idle():
    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)

        # The caller leaves; then, before the waiting call wakes, a release resumes the session.
        router.cancel_reserve("next")
        _release_two_sessions(router)
        router._admission_tick()

        with pytest.raises(asyncio.CancelledError):
            await call
        # g0/s19 and s20 resumed idle, s20 at its last prompt: 9,139 - 979 + 471 + 480 = 9,111.
        assert router._admission.charged_kv_fractions() == [pytest.approx(0.9111)]
        await router.close_generators()

    asyncio.run(run())


def test_a_tick_between_a_task_cancel_and_its_wake_up_skips_the_cancelled_call():
    """Monarch cancels a parked `reserve`, and a tick resumes its session before the task wakes
    up: the tick skips the cancelled call, and the task then uncharges it."""

    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)

        call.cancel()
        # Room frees, and a tick runs before the cancelled task wakes up.
        _release_two_sessions(router)
        router._admission_tick()
        with pytest.raises(asyncio.CancelledError):
            await call

        # Both paused sessions resume idle: no call is left to run.
        assert router._admission.charged_kv_fractions() == [pytest.approx(0.9111)]
        assert router._reservations == {}
        await router.close_generators()

    asyncio.run(run())


def test_a_waiting_call_whose_task_is_cancelled_is_uncharged():
    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)

        call.cancel()  # Monarch cancels the endpoint task, no cancel_reserve
        with pytest.raises(asyncio.CancelledError):
            await call
        await router.release_session("g0/s0", group_id=0)
        await router.release_session("g0/s1", group_id=0)

        # Both paused sessions resume idle: no call is left to run.
        assert router._admission.charged_kv_fractions() == [pytest.approx(0.9111)]
        assert router._reservations == {}
        await router.close_generators()

    asyncio.run(run())


def test_charged_kv_fraction_leaves_paused_sessions_out():
    async def run() -> None:
        router = await _router_over_its_kv_cache()

        keys = m.MetricsProcessor._aggregate_metrics(router.admission_metrics())
        # The charge leaves out paused g0/s19 and s20: 10,080 - 941 = 9,139. The paused gauge
        # carries them.
        assert keys["admission/charged_kv_fraction/max"] == pytest.approx(0.9139)
        assert keys["admission/paused_fraction/max"] == pytest.approx(0.0941)
        assert keys["admission/paused_fraction/mean"] == pytest.approx(0.0941)
        # Every unpaused session waits between calls: idle sessions carry the whole charge.
        assert keys["admission/charged_kv_fraction/idle/mean"] == pytest.approx(0.9139)
        assert keys["admission/charged_kv_fraction/running/mean"] == 0.0
        assert keys["admission/paused_sessions"] == 2
        # 3 paused, 1 resumed in the same tick: it never waited.
        assert keys["admission/pauses/sum"] == 2
        assert keys["admission/resumes/sum"] == 0
        await router.close_generators()

    asyncio.run(run())


def test_admission_metrics_raise_once_the_tick_task_died(monkeypatch):
    monkeypatch.setattr(inter_generator, "_ADMISSION_TICK_S", 0.001)

    async def run() -> None:
        router = await _router_over_its_kv_cache()
        call = await _parked_call(router)

        def broken_rebalance(*args, **kwargs):
            raise RuntimeError("rebalance failed")

        monkeypatch.setattr(router._admission, "rebalance", broken_rebalance)
        await asyncio.wait_for(asyncio.wait([router._admission_task]), timeout=5)

        # Nothing would wake the parked call: it fails, and so does every later endpoint call.
        with pytest.raises(RuntimeError, match="admission tick task stopped"):
            await asyncio.wait_for(call, timeout=5)
        with pytest.raises(RuntimeError, match="rebalance failed"):
            router.admission_metrics()
        with pytest.raises(RuntimeError, match="rebalance failed"):
            await router.reserve(
                "r9", routing_session_id="g0/s9", group_id=0, num_prompt_tokens=1
            )
        await router.close_generators()

    asyncio.run(run())
