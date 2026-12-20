# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_common import ShardPlacementResult
from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info
from torch.distributed.tensor import Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.distributed.fsdp_lifecycle import (
    configure_fsdp_deferred_gradient_reduction,
)
from torchtitan.distributed.storage_sharding.fsdp import FullyShardConfig
from torchtitan.models.common.moe.moe import RoutedExperts


class _TinyRoutedExperts(RoutedExperts):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class _FakeFSDPParamGroup:
    def __init__(self, module_params: list[tuple[nn.Module, str, nn.Parameter]]):
        self.fsdp_params = [
            SimpleNamespace(
                sharded_param=param,
                _param_fqn=fqn,
                _module_info=SimpleNamespace(module=mod),
            )
            for mod, fqn, param in module_params
        ]
        self.reduce_grads = True
        self.all_reduce_grads = True


class _FakeFSDPModel(nn.Module):
    def __init__(
        self,
        *,
        include_routed: bool = True,
        mixed_group: bool = False,
        extra_dedicated_routed: bool = False,
    ):
        super().__init__()
        self.dense = nn.Linear(4, 4, bias=False)
        self.routed = _TinyRoutedExperts() if include_routed else None
        self.routed_extra = _TinyRoutedExperts() if extra_dedicated_routed else None
        self.last_backward_calls: list[bool] = []
        self.reshard_after_backward_calls: list[bool] = []
        self.requires_gradient_sync_calls: list[bool] = []
        self.lazy_init_calls = 0

        dense_entry = (self.dense, "dense.weight", self.dense.weight)
        groups: list[_FakeFSDPParamGroup] = []
        if include_routed and not mixed_group:
            assert self.routed is not None
            self.dense_group = _FakeFSDPParamGroup([dense_entry])
            self.routed_group = _FakeFSDPParamGroup(
                [(self.routed.proj, "routed.proj.weight", self.routed.proj.weight)]
            )
            groups.extend([self.dense_group, self.routed_group])
        elif include_routed:
            assert self.routed is not None
            self.dense_group = _FakeFSDPParamGroup(
                [
                    dense_entry,
                    (
                        self.routed.proj,
                        "routed.proj.weight",
                        self.routed.proj.weight,
                    ),
                ]
            )
            self.routed_group = None
            groups.append(self.dense_group)
        else:
            self.dense_group = _FakeFSDPParamGroup([dense_entry])
            self.routed_group = None
            groups.append(self.dense_group)

        if self.routed_extra is not None:
            groups.append(
                _FakeFSDPParamGroup(
                    [
                        (
                            self.routed_extra.proj,
                            "routed_extra.proj.weight",
                            self.routed_extra.proj.weight,
                        )
                    ]
                )
            )

        state = SimpleNamespace(_fsdp_param_groups=groups)
        state._state_ctx = SimpleNamespace(all_states=[state])
        state._lazy_init = self._lazy_init
        self._state = state

    def _lazy_init(self) -> None:
        self.lazy_init_calls += 1

    def _get_fsdp_state(self):
        return self._state

    def set_is_last_backward(self, value: bool) -> None:
        self.last_backward_calls.append(value)

    def set_reshard_after_backward(self, value: bool) -> None:
        self.reshard_after_backward_calls.append(value)

    def set_requires_gradient_sync(self, value: bool) -> None:
        self.requires_gradient_sync_calls.append(value)


def test_storage_sharding_config_rejects_invalid_defer_options() -> None:
    with pytest.raises(ValueError, match="defer_gradient_reduction_scope"):
        FullyShardConfig(
            defer_gradient_reduction=True,
            defer_gradient_reduction_scope="dense",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="defer_gradient_reduction=True"):
        FullyShardConfig(defer_gradient_reduction_scope="routed_experts")

    with pytest.raises(ValueError, match="defer_gradient_reduction=True"):
        FullyShardConfig(reshard_after_backward_when_deferring=True)


def test_fully_shard_validate_model_guards_selective_defer_parallelism() -> None:
    cfg_routed = FullyShardConfig(
        defer_gradient_reduction=True,
        defer_gradient_reduction_scope="routed_experts",
        reshard_after_backward_when_deferring=True,
    )
    with pytest.raises(ValueError, match="defer_gradient_reduction_scope"):
        cfg_routed.validate_model(
            None,  # type: ignore[arg-type]
            parallelism=SimpleNamespace(  # type: ignore[arg-type]
                pipeline_parallel_degree=2, expert_parallel_degree=4
            ),
            training=None,  # type: ignore[arg-type]
            debug=None,  # type: ignore[arg-type]
        )

    cfg_reshard = FullyShardConfig(
        defer_gradient_reduction=True,
        reshard_after_backward_when_deferring=True,
    )
    with pytest.raises(ValueError, match="reshard_after_backward_when_deferring"):
        cfg_reshard.validate_model(
            None,  # type: ignore[arg-type]
            parallelism=SimpleNamespace(  # type: ignore[arg-type]
                pipeline_parallel_degree=2, expert_parallel_degree=1
            ),
            training=None,  # type: ignore[arg-type]
            debug=None,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="expert_parallel_degree > 1"):
        cfg_routed.validate_model(
            None,  # type: ignore[arg-type]
            parallelism=SimpleNamespace(  # type: ignore[arg-type]
                pipeline_parallel_degree=1, expert_parallel_degree=1
            ),
            training=None,  # type: ignore[arg-type]
            debug=None,  # type: ignore[arg-type]
        )

    cfg_routed.validate_model(
        None,  # type: ignore[arg-type]
        parallelism=SimpleNamespace(  # type: ignore[arg-type]
            pipeline_parallel_degree=1, expert_parallel_degree=4
        ),
        training=None,  # type: ignore[arg-type]
        debug=None,  # type: ignore[arg-type]
    )


def test_configure_fsdp_deferred_gradient_reduction_all_scope() -> None:
    model = _FakeFSDPModel()
    configure_fsdp_deferred_gradient_reduction(
        model,  # type: ignore[arg-type]
        is_last_backward=False,
        reshard_after_backward_when_deferring=False,
        scope="all",
    )
    assert model.last_backward_calls == [False]
    assert model.reshard_after_backward_calls == [False]
    assert model.requires_gradient_sync_calls == [False]

    configure_fsdp_deferred_gradient_reduction(
        model,  # type: ignore[arg-type]
        is_last_backward=False,
        reshard_after_backward_when_deferring=True,
        scope="all",
    )
    assert model.reshard_after_backward_calls == [False, True]
    assert model.requires_gradient_sync_calls == [False, False]


def test_configure_fsdp_deferred_gradient_reduction_routed_experts_only() -> None:
    model = _FakeFSDPModel()
    assert model.routed_group is not None
    # HSDP defaults all_reduce_grads=True; selective deferral must leave it intact.
    model.dense_group.all_reduce_grads = True
    model.routed_group.all_reduce_grads = True

    configure_fsdp_deferred_gradient_reduction(
        model,  # type: ignore[arg-type]
        is_last_backward=False,
        reshard_after_backward_when_deferring=True,
        scope="routed_experts",
    )
    assert model.last_backward_calls == [False]
    assert model.reshard_after_backward_calls == [True]
    assert model.requires_gradient_sync_calls == []
    assert model.dense_group.reduce_grads is True
    assert model.routed_group.reduce_grads is False
    assert model.dense_group.all_reduce_grads is True
    assert model.routed_group.all_reduce_grads is True

    configure_fsdp_deferred_gradient_reduction(
        model,  # type: ignore[arg-type]
        is_last_backward=True,
        reshard_after_backward_when_deferring=True,
        scope="routed_experts",
    )
    assert model.dense_group.reduce_grads is True
    assert model.routed_group.reduce_grads is True


def test_configure_fsdp_deferred_gradient_reduction_rejects_missing_or_mixed() -> None:
    with pytest.raises(ValueError, match="matched no dedicated RoutedExperts"):
        configure_fsdp_deferred_gradient_reduction(
            _FakeFSDPModel(include_routed=False),  # type: ignore[arg-type]
            is_last_backward=False,
            reshard_after_backward_when_deferring=True,
            scope="routed_experts",
        )

    # Both all-mixed and mixed+dedicated must fail fast naming the mixed group.
    for extra in (False, True):
        with pytest.raises(ValueError, match="found mixed group.*dense.weight"):
            configure_fsdp_deferred_gradient_reduction(
                _FakeFSDPModel(  # type: ignore[arg-type]
                    include_routed=True,
                    mixed_group=True,
                    extra_dedicated_routed=extra,
                ),
                is_last_backward=False,
                reshard_after_backward_when_deferring=True,
                scope="routed_experts",
            )


def test_configure_fsdp_deferred_gradient_reduction_with_real_fully_shard() -> None:
    """Exercise real PyTorch FSDP2 state, _fsdp_param_groups, and ParamModuleInfo."""
    if dist.is_initialized():
        pytest.skip("requires uninitialized process group")

    store = FakeStore()
    dist.init_process_group(backend="fake", rank=0, world_size=4, store=store)
    try:
        dp_mesh = DeviceMesh("cpu", [0, 1, 2, 3], mesh_dim_names=("dp",))
        edp_mesh = DeviceMesh("cpu", [[0, 1], [2, 3]], mesh_dim_names=("edp", "ep"))[
            "edp"
        ]
        dp_info = _get_mesh_info(dp_mesh, None)
        edp_info = _get_mesh_info(edp_mesh, None)

        class _Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dense = nn.Linear(4, 4, bias=False)
                self.routed = _TinyRoutedExperts()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.dense(x) + self.routed.proj(x)

        block = _Block()
        routed_params = set(block.routed.parameters())
        fully_shard(
            block,
            mesh=dp_mesh,
            reshard_after_forward=True,
            shard_placement_fn=lambda p: ShardPlacementResult(
                Shard(0), edp_info if p in routed_params else dp_info
            ),
        )
        root = nn.Sequential(block)
        fully_shard(root, mesh=dp_mesh, reshard_after_forward=True)

        configure_fsdp_deferred_gradient_reduction(
            root,  # type: ignore[arg-type]
            is_last_backward=False,
            reshard_after_backward_when_deferring=True,
            scope="routed_experts",
        )
        block_groups = block._get_fsdp_state()._fsdp_param_groups  # type: ignore[union-attr]
        assert len(block_groups) == 2
        reduce_flags = sorted(g.reduce_grads for g in block_groups)
        assert reduce_flags == [False, True]
        assert all(g.reshard_after_backward is True for g in block_groups)

        configure_fsdp_deferred_gradient_reduction(
            root,  # type: ignore[arg-type]
            is_last_backward=True,
            reshard_after_backward_when_deferring=True,
            scope="routed_experts",
        )
        assert all(g.reduce_grads is True for g in block_groups)
    finally:
        dist.destroy_process_group()
