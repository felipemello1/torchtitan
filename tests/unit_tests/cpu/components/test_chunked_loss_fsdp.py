# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import itertools
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.pipelining import PipelineStage
from torch.distributed.tensor import DTensor
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.pipeline_parallel import _build_pipeline_schedule
from torchtitan.training_engine import TrainingEngine


class _Decoder(torch.nn.Module):
    def __init__(self, *, tied=False, frozen=False):
        super().__init__()
        self.frozen_decoder = frozen
        self.tok_embeddings = torch.nn.Embedding(16, 8) if tied else None
        self.projection = torch.nn.Linear(8, 8)
        self.norm = torch.nn.LayerNorm(8)
        self.lm_head = torch.nn.Linear(8, 16)
        if tied:
            self.lm_head.weight = self.tok_embeddings.weight
        if frozen:
            self.projection.requires_grad_(False)
            self.norm.requires_grad_(False)

    def forward(self, inputs):
        if self.tok_embeddings is not None:
            inputs = self.tok_embeddings(inputs)
            if self.frozen_decoder:
                inputs = inputs.detach()
        return self.norm(self.projection(inputs))

    def sample_inputs(self, device):
        if self.tok_embeddings is not None:
            return torch.randint(16, (8,), device=device)
        return torch.randn(8, 8, device=device)


def _policies(head):
    state_ctx = head._get_fsdp_state()._state_ctx
    return state_ctx.is_last_backward, tuple(
        (
            state._auto_reshard_after_forward,
            tuple(
                (
                    group.post_forward_mesh_info,
                    group.reshard_after_backward,
                    group.reduce_grads,
                    group.all_reduce_grads,
                )
                for group in state._fsdp_param_groups
            ),
        )
        for state in state_ctx.all_states
    )


def _decoder_prefetch(head):
    state = head._get_fsdp_state()
    return tuple(
        tuple(group._post_forward_indices)
        for owner in state._state_ctx.all_states
        for group in owner._fsdp_param_groups
        if group not in state._fsdp_param_groups
    )


def _compare(actual, expected, label):
    if not torch.allclose(actual, expected, rtol=2e-5, atol=2e-6):
        difference = (actual - expected).abs().max().item()
        raise RuntimeError(f"{label}: maximum absolute difference {difference}")


def _recover_from_chunk_failure(model, loss_fn, count, set_policy, device):
    # Fail with earlier microbatches' full or HSDP partial gradients live.
    for _ in range(2):
        set_policy(False)
        inputs = model.sample_inputs(device)
        labels = torch.randint(16, (8,), device=device)
        loss, _ = loss_fn(model(inputs), labels, count)
        loss.backward()
    set_policy(True)
    inputs = model.sample_inputs(device)
    labels = torch.randint(16, (8,), device=device)
    hidden = model(inputs)
    expected_policies = _policies(model.lm_head)
    real_loss = loss_fn.loss_fn
    chunks = 0

    def fail_second_chunk(*args, **kwargs):
        nonlocal chunks
        chunks += 1
        if chunks == 2:
            raise RuntimeError("controlled chunk failure")
        return real_loss(*args, **kwargs)

    loss_fn.loss_fn = fail_second_chunk
    try:
        loss_fn(hidden, labels, count)
    except RuntimeError as error:
        if str(error) != "controlled chunk failure":
            raise
    else:
        raise RuntimeError("The controlled chunk failure did not execute")
    if _policies(model.lm_head) != expected_policies:
        raise RuntimeError("A failed chunk changed the caller's FSDP policy")
    del hidden
    model.reset_iter_state()
    if _policies(model.lm_head) != expected_policies:
        raise RuntimeError("FSDP reset changed the caller's policy")
    loss_fn.loss_fn = real_loss


def _exercise_pipeline_accumulation(rank, world_size, device):
    # A singleton PP group per rank exercises real schedule finalization while
    # all four ranks participate in HSDP's sharding and replica collectives.
    pipeline_groups = [dist.new_group([index]) for index in range(world_size)]
    for schedule_name, replicated, deferred, frozen, tied in itertools.product(
        ("GPipe", "1F1B"), (False, True), (False, True), (False, True), (False, True)
    ):
        mesh = init_device_mesh(
            device.type,
            (2, 2) if replicated else (world_size,),
            mesh_dim_names=("dp_replicate", "dp_shard")
            if replicated
            else ("dp_shard",),
        )
        torch.manual_seed(42)
        model = _Decoder(tied=tied, frozen=frozen).to(device)
        reference = copy.deepcopy(model)
        fully_shard(model.projection, mesh=mesh)
        modules = [model.norm, model.lm_head]
        if tied:
            modules.insert(0, model.tok_embeddings)
        fully_shard(modules, mesh=mesh, reshard_after_forward=False)
        fully_shard(model, mesh=mesh)
        loss_fn = ChunkedLossWrapper.Config(num_chunks=4).build()
        loss_fn.set_lm_head(model.lm_head)
        count = torch.tensor(48, device=device)
        stage = PipelineStage(model, 0, 1, device, group=pipeline_groups[rank])
        schedule = _build_pipeline_schedule(
            parallelism=ParallelismConfig(pipeline_parallel_schedule=schedule_name),
            num_microbatches=3,
            stages=[stage],
            loss_fn=partial(loss_fn, global_loss_token_counts=count),
        )
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.01, momentum=0.9, foreach=True
        )
        reference_optimizer = torch.optim.SGD(
            reference.parameters(), lr=0.01, momentum=0.9, foreach=True
        )
        label = f"{schedule_name}/{replicated=}/{deferred=}/{frozen=}/{tied=}"
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            for accumulation in range(2):
                torch.manual_seed(1000 + 100 * step + 10 * rank + accumulation)
                inputs = [model.sample_inputs(device) for _ in range(3)]
                targets = [torch.randint(16, (8,), device=device) for _ in range(3)]
                model.set_requires_all_reduce(accumulation == 1)
                losses = []
                with patch.object(
                    dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single
                ) as reduce_scatter:
                    # Metadata inference is a separate discarded backward.
                    cleanup = schedule.register_post_metadata_inference_cleanup(
                        reduce_scatter.reset_mock
                    )
                    try:
                        schedule.step(
                            arg_mbs=[(value,) for value in inputs],
                            target_mbs=targets,
                            losses=losses,
                            return_outputs=False,
                            finalize_gradients=not deferred or accumulation == 1,
                        )
                    finally:
                        cleanup.remove()
                expected_reductions = (
                    (1 if frozen else 2) if not deferred or accumulation == 1 else 0
                )
                if reduce_scatter.call_count != expected_reductions:
                    raise RuntimeError(
                        f"{label}/{accumulation=}: expected {expected_reductions} "
                        f"reductions at finalization, got {reduce_scatter.call_count}"
                    )
                for value, target, loss in zip(inputs, targets, losses, strict=True):
                    expected_loss = (
                        torch.nn.functional.cross_entropy(
                            reference.lm_head(reference(value)), target, reduction="sum"
                        )
                        / count
                    )
                    expected_loss.backward()
                    _compare(loss.detach(), expected_loss.detach(), f"{label}/loss")
            for (name, parameter), (_, expected) in zip(
                model.named_parameters(), reference.named_parameters(), strict=True
            ):
                if parameter.requires_grad:
                    dist.all_reduce(expected.grad)
                    expected.grad.div_(world_size)
                    _compare(
                        parameter.grad.full_tensor(),
                        expected.grad,
                        f"{label}/{name}/gradient",
                    )
            optimizer.step()
            reference_optimizer.step()
            for (name, parameter), (_, expected) in zip(
                model.named_parameters(), reference.named_parameters(), strict=True
            ):
                _compare(parameter.full_tensor(), expected, f"{label}/{name}/updated")


def _exercise_multi_output_head(device, world_size):
    mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("dp_shard",))
    torch.manual_seed(42)
    model = _Decoder(frozen=True).to(device)
    reference = copy.deepcopy(model)
    fully_shard([model.norm, model.lm_head], mesh=mesh, reshard_after_forward=False)
    fully_shard(model, mesh=mesh)
    loss_fn = ChunkedLossWrapper.Config(num_chunks=2).build()
    loss_fn.set_lm_head(model.lm_head)

    def two_output_loss(predictions, labels, count):
        losses = [
            torch.nn.functional.cross_entropy(prediction, label, reduction="sum")
            for prediction, label in zip(predictions, labels, strict=True)
        ]
        return (losses[0] + 0.25 * losses[1]) / count, {}

    loss_fn.loss_fn = two_output_loss
    inputs = model.sample_inputs(device)
    labels = tuple(torch.randint(16, (8,), device=device) for _ in range(2))
    count = torch.tensor(16, device=device)
    hidden = model(inputs)
    events = []
    forward_hook = model.lm_head.register_forward_pre_hook(
        lambda *_: events.append("forward")
    )
    unshard = model.lm_head.unshard

    def record_unshard():
        events.append("unshard")
        return unshard()

    group = model.lm_head._get_fsdp_state()._fsdp_param_groups[0]
    reshard = group.reshard

    def record_reshard():
        was_unsharded = group.is_unsharded
        reshard()
        if was_unsharded and group.is_sharded:
            events.append("reshard")

    try:
        with (
            patch.object(model.lm_head, "unshard", record_unshard),
            patch.object(group, "reshard", record_reshard),
        ):
            loss, _ = loss_fn((hidden, hidden * 0.5), labels, count)
    finally:
        forward_hook.remove()
    if events != ["unshard"] + ["forward"] * (2 * loss_fn.num_chunks) + ["reshard"]:
        raise RuntimeError(f"Unexpected multi-output head pass order: {events}")
    ref_hidden = reference(inputs)
    expected_loss, _ = two_output_loss(
        (reference.lm_head(ref_hidden), reference.lm_head(ref_hidden * 0.5)),
        labels,
        count,
    )
    expected_loss.backward()
    _compare(loss.detach(), expected_loss.detach(), "multi-output/loss")
    for (name, parameter), (_, expected) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if parameter.requires_grad:
            dist.all_reduce(expected.grad)
            expected.grad.div_(world_size)
            _compare(
                parameter.grad.full_tensor(),
                expected.grad,
                f"multi-output/{name}/gradient",
            )


def _advantage_weighted_loss(logits, labels, count, *, advantages):
    nll = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    return (nll * advantages).sum() / count, {}


class TestChunkedLossFSDP(DTensorTestBase):
    device_type = "cpu"

    @property
    def world_size(self):
        return 4

    @with_comms
    def test_forward_only_groups_keep_every_gradient(self):
        # The first num_zero_groups of 4 groups have advantage 0 on every rank. With 4, the last
        # group still runs a backward, and every gradient is 0.
        torch.set_num_threads(1)
        device = torch.device(self.device_type, self.rank)
        for replicated, deferred, num_zero_groups in itertools.product(
            (False, True), (False, True), (2, 4)
        ):
            mesh = init_device_mesh(
                self.device_type,
                (2, 2) if replicated else (self.world_size,),
                mesh_dim_names=("dp_replicate", "dp_shard")
                if replicated
                else ("dp_shard",),
            )
            torch.manual_seed(42)
            model = _Decoder().to(device)
            fully_shard(model.projection, mesh=mesh)
            fully_shard(
                [model.norm, model.lm_head], mesh=mesh, reshard_after_forward=False
            )
            fully_shard(model, mesh=mesh)
            loss_fn = ChunkedLossWrapper.Config(num_chunks=4).build()
            loss_fn.set_lm_head(model.lm_head)
            loss_fn.loss_fn = _advantage_weighted_loss

            engine = object.__new__(TrainingEngine)
            engine.model_parts = [model]
            engine.loss_fn = loss_fn
            engine.config = SimpleNamespace(
                debug=SimpleNamespace(spmd_typechecking=False)
            )
            engine.parallelism_context = SimpleNamespace(
                pp_enabled=False,
                dp_replicate_enabled=replicated,
                activate_spmd=lambda **kwargs: nullcontext(),
            )
            all_gathers_per_group = []
            run_group = engine._non_pp_forward_backward_microbatch

            def record_group(*, run_backward, **kwargs):
                with patch.object(
                    dist, "all_gather_single", wraps=dist.all_gather_single
                ) as all_gather:
                    loss = run_group(run_backward=run_backward, **kwargs)
                all_gathers_per_group.append(all_gather.call_count)
                # A leftover root would make the next forward skip FSDP's root hooks.
                state = model._get_fsdp_state()
                if state._state_ctx.iter_forward_root is not None:
                    raise RuntimeError(f"FSDP forward still open, {run_backward=}")
                if not run_backward and state._comm_ctx.post_forward_order:
                    raise RuntimeError("A forward-only group left its forward order")
                return loss

            engine._non_pp_forward_backward_microbatch = record_group
            torch.manual_seed(1000 + self.rank)
            groups = [
                (
                    model.sample_inputs(device),
                    torch.randint(16, (8,), device=device),
                    {},
                    {
                        "advantages": torch.randn(8, device=device)
                        * (index >= num_zero_groups)
                    },
                )
                for index in range(4)
            ]

            def run(step_groups, num_forward_only_groups):
                model.zero_grad(set_to_none=True)
                all_gathers_per_group.clear()
                loss, _ = engine._forward_backward_body(
                    step_groups,
                    torch.tensor(32, device=device),
                    defer_fsdp_gradient_reduction=deferred,
                    num_forward_only_groups=num_forward_only_groups,
                )
                gradients = {
                    name: parameter.grad.to_local().clone()
                    for name, parameter in model.named_parameters()
                }
                return loss, gradients, list(all_gathers_per_group)

            num_forward_only = min(num_zero_groups, 3)
            full_loss, full_gradients, _ = run(groups, 0)
            _, _, expected_all_gathers = run(groups[num_forward_only:], 0)
            loss, gradients, all_gathers = run(groups, num_forward_only)

            label = f"{replicated=}/{deferred=}/{num_zero_groups=}"
            if not torch.equal(loss, full_loss):
                raise RuntimeError(f"{label}: loss {loss} != {full_loss}")
            for name, expected in full_gradients.items():
                if self.device_type == "cpu":
                    if not torch.equal(gradients[name], expected):
                        raise RuntimeError(f"{label}: the gradient of {name} changed")
                else:
                    # NCCL may add the ranks' terms in another order from call to call.
                    _compare(gradients[name], expected, f"{label}/{name}")
                if expected.any() != (num_zero_groups < 4):
                    raise RuntimeError(f"{label}: unexpected zeros in {name}")
            # A backward group all-gathers as if no forward-only group ran before it.
            if all_gathers[num_forward_only:] != expected_all_gathers:
                raise RuntimeError(
                    f"{label}: all-gathers {all_gathers}, expected "
                    f"{expected_all_gathers} in the backward groups"
                )

    @with_comms
    def test_accumulation_and_recovery(self):
        torch.set_num_threads(1)
        device = torch.device(self.device_type, self.rank)
        for layout, replicated, deferred, frozen in itertools.product(
            ("separate", "grouped", "tied"), (False, True), (False, True), (False, True)
        ):
            with self.subTest(
                layout=layout, replicated=replicated, deferred=deferred, frozen=frozen
            ):
                mesh = init_device_mesh(
                    self.device_type,
                    (2, 2) if replicated else (self.world_size,),
                    mesh_dim_names=("dp_replicate", "dp_shard")
                    if replicated
                    else ("dp_shard",),
                )
                torch.manual_seed(42)
                model = _Decoder(tied=layout == "tied", frozen=frozen).to(device)
                reference = copy.deepcopy(model)
                fully_shard(model.projection, mesh=mesh)
                if layout != "separate":
                    modules = [model.norm, model.lm_head]
                    if layout == "tied":
                        modules.insert(0, model.tok_embeddings)
                    fully_shard(
                        modules,
                        mesh=mesh,
                        reshard_after_forward=False,
                    )
                else:
                    fully_shard(model.norm, mesh=mesh)
                    fully_shard(model.lm_head, mesh=mesh, reshard_after_forward=False)
                fully_shard(model, mesh=mesh)
                loss_fn = ChunkedLossWrapper.Config(num_chunks=4).build()
                loss_fn.set_lm_head(model.lm_head)
                optimizer = torch.optim.SGD(
                    model.parameters(), lr=0.01, momentum=0.9, foreach=True
                )
                reference_optimizer = torch.optim.SGD(
                    reference.parameters(), lr=0.01, momentum=0.9, foreach=True
                )
                count = torch.tensor(24, device=device)

                def set_policy(final):
                    model.set_requires_gradient_sync(final or not deferred)
                    model.set_reshard_after_backward(final or not deferred)
                    model.set_is_last_backward(final if deferred else True)
                    if replicated:
                        model.set_requires_all_reduce(final)

                _recover_from_chunk_failure(model, loss_fn, count, set_policy, device)

                for step in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    reference_optimizer.zero_grad(set_to_none=True)
                    with patch.object(
                        dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single
                    ) as reduce_scatter:
                        for microbatch in range(3):
                            final = microbatch == 2
                            set_policy(final)
                            torch.manual_seed(
                                1000 + 100 * step + 10 * self.rank + microbatch
                            )
                            inputs = model.sample_inputs(device)
                            labels = torch.randint(16, (8,), device=device)
                            hidden = model(inputs)
                            expected_policies = _policies(model.lm_head)
                            decoder_prefetch = _decoder_prefetch(model.lm_head)
                            events = []
                            forward_hook = model.lm_head.register_forward_pre_hook(
                                lambda *_: events.append("forward")
                            )
                            unshard = model.lm_head.unshard

                            def record_unshard():
                                events.append("unshard")
                                return unshard()

                            try:
                                with patch.object(
                                    model.lm_head, "unshard", record_unshard
                                ):
                                    loss, _ = loss_fn(hidden, labels, count)
                            finally:
                                forward_hook.remove()
                            if events != ["unshard"] + ["forward"] * loss_fn.num_chunks:
                                raise RuntimeError(
                                    f"Unexpected head pass order: {events}"
                                )
                            if (
                                not frozen
                                and _decoder_prefetch(model.lm_head) != decoder_prefetch
                            ):
                                raise RuntimeError(
                                    "Chunk backward cleared decoder prefetch state"
                                )
                            if _policies(model.lm_head) != expected_policies:
                                raise RuntimeError(
                                    "Chunked loss changed the caller's FSDP policy"
                                )
                            if (
                                layout == "separate"
                                and not frozen
                                and (final or not deferred)
                            ):
                                assert isinstance(
                                    model.lm_head.weight, DTensor
                                )  # resharded
                            with patch.object(
                                dist, "all_gather_single", wraps=dist.all_gather_single
                            ) as all_gather:
                                loss.backward()
                            # The head group is not gathered again in backward:
                            # projection is, and so is a separately sharded norm.
                            # FSDP stops implicit backward prefetch at each
                            # forward's start, here the chunks' head forward, so
                            # norm's gather no longer runs early inside loss_fn.
                            expected_gathers = (
                                0 if frozen else (2 if layout == "separate" else 1)
                            )
                            if all_gather.call_count != expected_gathers:
                                raise RuntimeError(
                                    f"Expected {expected_gathers} backward all-gathers, "
                                    f"got {all_gather.call_count}"
                                )
                            expected_loss = (
                                torch.nn.functional.cross_entropy(
                                    reference.lm_head(reference(inputs)),
                                    labels,
                                    reduction="sum",
                                )
                                / count
                            )
                            expected_loss.backward()
                            _compare(loss.detach(), expected_loss.detach(), "loss")
                    if deferred:
                        expected_reductions = (
                            1 if frozen else (3 if layout == "separate" else 2)
                        )
                        if reduce_scatter.call_count != expected_reductions:
                            raise RuntimeError(
                                f"Expected {expected_reductions} reductions after accumulation, "
                                f"got {reduce_scatter.call_count}"
                            )
                    for (name, parameter), (_, expected) in zip(
                        model.named_parameters(),
                        reference.named_parameters(),
                        strict=True,
                    ):
                        if parameter.requires_grad:
                            dist.all_reduce(expected.grad)
                            expected.grad.div_(self.world_size)
                            _compare(
                                parameter.grad.full_tensor(),
                                expected.grad,
                                f"{name}/gradient",
                            )
                    optimizer.step()
                    reference_optimizer.step()
                    for (name, parameter), (_, expected) in zip(
                        model.named_parameters(),
                        reference.named_parameters(),
                        strict=True,
                    ):
                        _compare(parameter.full_tensor(), expected, f"{name}/updated")

        _exercise_pipeline_accumulation(self.rank, self.world_size, device)
        _exercise_multi_output_head(device, self.world_size)
