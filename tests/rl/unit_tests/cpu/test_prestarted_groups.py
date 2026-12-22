# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`AsyncLoopConfig.num_prestarted_groups`: the next groups start their envs before their active slot
opens, and generate only after it does. Runs the real controller loops, work buffer and router."""

import asyncio
import inspect
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from monarch.actor import ActorError, concurrent_endpoint, this_host

from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.monarch.router import InterGeneratorRouterActor
from torchtitan.rl.actors.system import ServiceHandle
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.controller.work_buffer import (
    RolloutGroupWork,
    RolloutGroupWorkBuffer,
)
from torchtitan.rl.generator.types import RequestSampling
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import RolloutGroup
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker, Rollouter
from torchtitan.rl.rollout.token_env import TokenEnvOutput
from torchtitan.rl.rollout.types import Prompt, RolloutStatus
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter

_SAMPLING = RequestSampling(stop_token_ids=[], num_topk_logprobs=0, seed=None)


class _LocalHandle:
    """An actor handle whose endpoints run `target`'s methods in this process."""

    def __init__(self, target) -> None:
        self._target = target

    def __getattr__(self, name: str) -> SimpleNamespace:
        method = getattr(self._target, name)

        async def call(*args, **kwargs):
            result = method(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result

        return SimpleNamespace(call=call, call_one=call, broadcast=method)


class _Generator:
    """Records which groups generate. Fails every call once closed, as `Generator` does."""

    def __init__(self) -> None:
        self.generated_group_ids: list[int] = []
        self.closed = False

    async def generate(self, prompt: Prompt, *, group_id: int, **kwargs) -> None:
        if self.closed:
            raise RuntimeError("generator is closed")
        self.generated_group_ids.append(group_id)

    async def close(self) -> None:
        self.closed = True

    async def release_groups(self, group_ids: list[int]) -> None:
        pass

    async def release_sessions(self, session_ids: list[str]) -> None:
        pass


def _controller(generator: _Generator, *, async_loop: AsyncLoopConfig) -> Controller:
    """A controller around the real router and one fake generator."""
    handle = _LocalHandle(generator)
    router = InterGeneratorRouter.Config().build(
        generators=[ServiceHandle(all_ranks=handle, rank0=handle)]
    )
    controller = object.__new__(Controller)
    controller.config = SimpleNamespace(async_loop=async_loop)
    controller.generator_router = _LocalHandle(router)
    controller.router = router
    controller._sampling = _SAMPLING
    controller.rollout_recorder = SimpleNamespace(
        record=lambda **kwargs: None, close=lambda: None
    )
    return controller


async def _run_ready_tasks() -> None:
    """Let every task that can make progress run until it blocks. Nothing here waits on a timer."""
    for _ in range(100):
        await asyncio.sleep(0)


class _RolloutLoops:
    """The controller's rollout loops over a real buffer with 4 active slots. Each group starts its
    env, makes one model call, and ends. `failing_group_ids` fail before the model call."""

    def __init__(
        self, *, num_prestarted_groups: int, failing_group_ids: tuple[int, ...] = ()
    ) -> None:
        self.generator = _Generator()
        self.started_group_ids: list[int] = []
        self.failing_group_ids = failing_group_ids
        self.controller = _controller(
            self.generator, async_loop=AsyncLoopConfig(num_samples_per_prompt=1)
        )
        self.controller._rollouter = SimpleNamespace(
            run_group_rollouts=self.run_group_rollouts
        )
        self.buffer = RolloutGroupWorkBuffer.Config().build(
            max_active_rollout_groups=4,
            window_size=None,
            num_prestarted_groups=num_prestarted_groups,
        )
        self.num_loops = 4 + num_prestarted_groups

    async def run_group_rollouts(
        self, *, generate_fn: Callable, group_id: int, **kwargs
    ) -> RolloutGroup:
        self.started_group_ids.append(group_id)
        if group_id in self.failing_group_ids:
            raise RuntimeError("no env started")
        await generate_fn(
            Prompt(token_ids=[1]),
            request_id=f"group={group_id}",
            group_id=group_id,
            sampling_config=_SAMPLING,
        )
        return RolloutGroup(group_id=group_id, rollouts=[])

    async def __aenter__(self) -> "_RolloutLoops":
        async def add_groups() -> None:
            group_id = 0
            while await self.buffer.wait_for_slot():
                await self.buffer.add_work(
                    RolloutGroupWork(group_id=group_id, sample=None)
                )
                group_id += 1

        self.tasks = [asyncio.create_task(add_groups())] + [
            asyncio.create_task(
                self.controller._rollout_loop(
                    group_buffer=self.buffer,
                    generate_fn=self.controller._make_generate_fn(),
                    release_session_fn=None,
                )
            )
            for _ in range(self.num_loops)
        ]
        await _run_ready_tasks()
        return self

    async def __aexit__(self, *exc_info) -> None:
        # As `Controller.run` ends: a held group's rollouts still wait, so cancel their loops.
        await self.buffer.close()
        for task in self.tasks:
            task.cancel()
        results = await asyncio.gather(*self.tasks, return_exceptions=True)
        assert not [result for result in results if isinstance(result, Exception)]

    async def release(self, count: int, *, reason: str) -> None:
        await self.buffer.release_active_groups(count, reason=reason)
        await _run_ready_tasks()


@pytest.mark.parametrize("num_prestarted_groups", [0, 2])
def test_prestarted_groups_start_early_but_generate_only_with_a_slot(
    num_prestarted_groups: int,
) -> None:
    """The groups that generate are the same with and without prestarted groups."""

    async def run() -> None:
        async with _RolloutLoops(num_prestarted_groups=num_prestarted_groups) as loops:

            def check(num_slots_opened: int) -> None:
                assert loops.generator.generated_group_ids == list(
                    range(num_slots_opened)
                )
                assert loops.started_group_ids == list(
                    range(num_slots_opened + num_prestarted_groups)
                )
                gauges = {
                    metric.key: metric.value.value for metric in loops.buffer.metrics()
                }
                assert gauges["rollout_buffer/num_groups_prestarted"] == (
                    num_prestarted_groups
                )

            check(num_slots_opened=4)

            # A finished group keeps its slot until it is trained or dropped.
            for _ in range(4):
                await loops.buffer.take_finalized()
            await _run_ready_tasks()
            check(num_slots_opened=4)

            await loops.release(2, reason="trained")
            check(num_slots_opened=6)
            await loops.release(1, reason="untrainable_group")
            check(num_slots_opened=7)

    asyncio.run(run())


def test_prestarted_group_that_fails_early_still_waits_for_its_slot() -> None:
    """Group 4 fails while it waits. Dropping it frees a slot, so it must take one first: otherwise
    5 groups would generate or wait for training with 4 slots."""

    async def run() -> None:
        async with _RolloutLoops(
            num_prestarted_groups=1, failing_group_ids=(4,)
        ) as loops:
            for _ in range(4):
                await loops.buffer.take_finalized()
            take_group_4 = asyncio.create_task(loops.buffer.take_finalized())
            await _run_ready_tasks()
            assert loops.started_group_ids == [0, 1, 2, 3, 4]
            assert not take_group_4.done()

            # Group 4 takes the slot. Group 5 takes its place among the prestarted groups.
            await loops.release(1, reason="trained")
            metrics = m.MetricsProcessor._aggregate_metrics(
                take_group_4.result().metrics
            )
            assert metrics["rollout/group_failures/sum"] == 1.0
            assert metrics["rollout/prestart_to_active_slot_s/mean"] > 0.0
            assert loops.generator.generated_group_ids == [0, 1, 2, 3]

            await loops.release(1, reason="untrainable_group")
            assert loops.generator.generated_group_ids == [0, 1, 2, 3, 5]

    asyncio.run(run())


class _BusyGenerator(_Generator):
    """Its calls run until it closes."""

    def __init__(self) -> None:
        super().__init__()
        self.close_event = asyncio.Event()

    async def generate(self, prompt: Prompt, **kwargs) -> None:
        await super().generate(prompt, **kwargs)
        await self.close_event.wait()
        raise RuntimeError("generator closed before the request finished")

    async def close(self) -> None:
        await super().close()
        self.close_event.set()


class _Env:
    """A `TokenEnv` that starts at once. Its start and its close go on the two queues."""

    def __init__(self, started: asyncio.Queue, closed: asyncio.Queue) -> None:
        self.started = started
        self.closed = closed

    async def init(self) -> TokenEnvOutput:
        self.started.put_nowait(self)
        return TokenEnvOutput(
            next_prompt=Prompt(token_ids=[1]), status=RolloutStatus.ONGOING
        )

    async def close(self) -> None:
        self.closed.put_nowait(self)


@pytest.mark.parametrize("training_crashes", [False, True])
def test_the_envs_of_prestarted_groups_close_when_training_ends(
    training_crashes: bool,
) -> None:
    """2 groups of 2 rollouts wait for the single slot when training ends. They never generate.

    training completes    their envs close before the validation after training
    training crashes      their envs close in `Controller.close`
    """
    generator = _BusyGenerator()
    controller = _controller(
        generator,
        async_loop=AsyncLoopConfig(
            num_training_steps=1,
            target_offpolicy_steps=0,
            num_prompts_per_train_step=1,
            num_samples_per_prompt=2,
            num_prestarted_groups=2,
            validation=ValidationConfig(
                validate_at_step_0=False, validate_after_training=True
            ),
        ),
    )
    started: asyncio.Queue[_Env] = asyncio.Queue()
    closed: asyncio.Queue[_Env] = asyncio.Queue()

    class _Worker(MessageEnvRolloutWorker):
        def make_env_group(self, *, sample, group_size: int) -> list[_Env]:
            return [_Env(started, closed) for _ in range(group_size)]

        def flush_process_metrics(self, group_id: int) -> list[m.Metric]:
            return []

    async def close_worker() -> None:
        pass

    worker = object.__new__(_Worker)
    rollouter = object.__new__(Rollouter)
    rollouter._config = SimpleNamespace(
        run_group_drain_timeout_s=60.0, worker_close_timeout_s=60.0
    )
    rollouter._worker_actors = SimpleNamespace(
        run_group=SimpleNamespace(choose=worker.run_group),
        close=SimpleNamespace(call=close_worker),
    )
    rollouter._actor_system = SimpleNamespace(stop_rollout_workers=close_worker)
    rollouter._inflight_run_group_calls = set()
    rollouter._training_dataloader = iter((group_id, None) for group_id in range(100))

    async def train_one_step(*args, **kwargs) -> None:
        for _ in range(6):
            await started.get()
        await _run_ready_tasks()
        if training_crashes:
            raise RuntimeError("training crashed")

    async def validate(*, step: int) -> list[m.Metric]:
        for _ in range(4):
            await closed.get()
        return []

    async def wait_forever(*args, **kwargs) -> None:
        await asyncio.Event().wait()

    controller._rollouter = rollouter
    controller.start_step = 0
    controller.trainer = None
    controller.actor_system = None
    controller.metrics_processor = SimpleNamespace(
        log=lambda **kwargs: None, close=lambda: None
    )
    controller._validation_tasks = []
    controller._model_state_dict_pull_tasks = []
    controller._has_pending_validation = False
    controller._trainer_loop = train_one_step
    controller._training_batch_builder_loop = wait_forever
    controller._generator_loop = wait_forever
    controller.validate = validate

    async def run() -> None:
        if training_crashes:
            with pytest.raises(RuntimeError, match="training crashed"):
                await controller.run()
        else:
            await controller.run()

        # Group 0 still generates, until the generators close.
        await controller.close()
        assert closed.qsize() == (6 if training_crashes else 2)
        assert set(generator.generated_group_ids) == {0}
        assert controller.router._reservations == {}

    # Below the 60 s drain timeout: the held calls must fail, not wait it out.
    asyncio.run(asyncio.wait_for(run(), timeout=20))


def test_a_cancelled_call_leaves_its_group_held() -> None:
    """One rollout gives up while its group waits for a slot. Its sibling still waits for `admit_group`."""

    async def run() -> None:
        router = _controller(_Generator(), async_loop=AsyncLoopConfig()).router
        router.hold_group(1)
        calls = [
            asyncio.create_task(
                router.reserve(request_id, group_id=1, routing_session_id=None)
            )
            for request_id in ("r0", "r1")
        ]
        await _run_ready_tasks()
        calls[0].cancel()
        await _run_ready_tasks()
        assert calls[0].cancelled() and not calls[1].done()

        router.admit_group(1)
        await calls[1]
        assert set(router._reservations) == {"r1"}

    asyncio.run(run())


def test_a_held_call_does_not_block_the_router_actor() -> None:
    """Over real Monarch: while a call of group 1 waits, the router still serves group 0 and the
    `admit_group` that ends the wait."""

    async def run() -> None:
        procs = this_host().spawn_procs(per_host={"procs": 1})
        try:
            router = procs.spawn(
                "router",
                InterGeneratorRouterActor,
                InterGeneratorRouter.Config(),
                generators=[ServiceHandle(all_ranks=None, rank0="generator 0")],
            )
            await router.hold_group.call_one(1)
            held_call = asyncio.ensure_future(
                router.reserve.call_one("r1", group_id=1, routing_session_id=None)
            )
            assert "generator 0" == await router.reserve.call_one(
                "r0", group_id=0, routing_session_id=None
            )
            assert not held_call.done()

            await router.admit_group.call_one(1)
            assert await held_call == "generator 0"
        finally:
            await procs.stop()

    asyncio.run(asyncio.wait_for(run(), timeout=60))


class _GeneratorActor(Actor):
    """Records its `close`."""

    def __init__(self) -> None:
        self.closed = False

    @concurrent_endpoint
    async def close(self) -> None:
        self.closed = True

    @concurrent_endpoint
    async def is_closed(self) -> bool:
        return self.closed


@pytest.mark.parametrize("has_held_group", [False, True])
def test_the_router_actor_closes_its_generators(has_held_group: bool) -> None:
    """Over real Monarch: `close_generators` closes the generator. A held group's waiting call fails, and
    so does a later one, e.g. from an env that was still starting."""

    async def run() -> None:
        procs = this_host().spawn_procs(per_host={"procs": 1})
        try:
            generator = procs.spawn("generator", _GeneratorActor)
            router = procs.spawn(
                "router",
                InterGeneratorRouterActor,
                InterGeneratorRouter.Config(),
                generators=[ServiceHandle(all_ranks=generator, rank0=generator)],
            )

            def reserve(request_id: str) -> asyncio.Future:
                return asyncio.ensure_future(
                    router.reserve.call_one(
                        request_id, group_id=1, routing_session_id=None
                    )
                )

            held_calls = []
            if has_held_group:
                await router.hold_group.call_one(1)
                held_calls.append(reserve("waiting"))

            await router.close_generators.call_one()
            assert await generator.is_closed.call_one()

            if has_held_group:
                held_calls.append(reserve("later"))
            for call in held_calls:
                with pytest.raises(ActorError, match="training ended before group 1"):
                    await call
        finally:
            await procs.stop()

    asyncio.run(asyncio.wait_for(run(), timeout=60))
