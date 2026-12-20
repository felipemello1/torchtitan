# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from torchtitan.distributed.fsdp_lifecycle import (
    configure_fsdp_deferred_gradient_reduction,
)
from torchtitan.distributed.storage_sharding.fsdp import FullyShardConfig
from torchtitan.models.common.moe.moe import RoutedExperts


class _StubRoutedExperts(RoutedExperts):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.w13 = nn.Parameter(torch.empty(2, 4))

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class _FakeFSDPParamGroup:
    def __init__(self, params: list[nn.Parameter]) -> None:
        self.fsdp_params = [SimpleNamespace(sharded_param=p) for p in params]
        self.reduce_grads = True
        self.all_reduce_grads = False


class _FakeFSDPModel(nn.Module):
    def __init__(self, *, include_routed: bool = True, mixed_group: bool = False):
        super().__init__()
        self.dense = nn.Linear(4, 4, bias=False)
        self.routed = _StubRoutedExperts() if include_routed else None
        self.last_backward_calls: list[bool] = []
        self.reshard_after_backward_calls: list[bool] = []
        self.requires_gradient_sync_calls: list[bool] = []
        self.lazy_init_calls = 0

        if include_routed and not mixed_group:
            assert self.routed is not None
            self.dense_group = _FakeFSDPParamGroup(list(self.dense.parameters()))
            self.routed_group = _FakeFSDPParamGroup(list(self.routed.parameters()))
            groups = [self.dense_group, self.routed_group]
        elif include_routed:
            assert self.routed is not None
            self.dense_group = _FakeFSDPParamGroup(
                list(self.dense.parameters()) + list(self.routed.parameters())
            )
            self.routed_group = None
            groups = [self.dense_group]
        else:
            self.dense_group = _FakeFSDPParamGroup(list(self.dense.parameters()))
            self.routed_group = None
            groups = [self.dense_group]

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
    with pytest.raises(ValueError, match="pipeline_parallel_degree > 1"):
        cfg_routed.validate_model(
            None,
            parallelism=SimpleNamespace(
                pipeline_parallel_degree=2, expert_parallel_degree=4
            ),
            training=None,
            debug=None,
        )

    with pytest.raises(ValueError, match="expert_parallel_degree > 1"):
        cfg_routed.validate_model(
            None,
            parallelism=SimpleNamespace(
                pipeline_parallel_degree=1, expert_parallel_degree=1
            ),
            training=None,
            debug=None,
        )

    cfg_routed.validate_model(
        None,
        parallelism=SimpleNamespace(
            pipeline_parallel_degree=1, expert_parallel_degree=4
        ),
        training=None,
        debug=None,
    )


def test_configure_fsdp_deferred_gradient_reduction_all_scope() -> None:
    model = _FakeFSDPModel()
    configure_fsdp_deferred_gradient_reduction(
        model,  # type: ignore[arg-type]
        is_last_backward=False,
        reshard_after_backward=False,
        scope="all",
    )
    assert model.last_backward_calls == [False]
    assert model.reshard_after_backward_calls == [False]
    assert model.requires_gradient_sync_calls == [False]

    configure_fsdp_deferred_gradient_reduction(
        model,  # type: ignore[arg-type]
        is_last_backward=False,
        reshard_after_backward=True,
        scope="all",
    )
    assert model.reshard_after_backward_calls == [False, True]
    assert model.requires_gradient_sync_calls == [False, False]


def test_configure_fsdp_deferred_gradient_reduction_routed_experts_only() -> None:
    model = _FakeFSDPModel()
    assert model.routed_group is not None
    # HSDP all_reduce_grads must remain untouched by selective reduce_grads updates.
    model.dense_group.all_reduce_grads = False
    model.routed_group.all_reduce_grads = False

    configure_fsdp_deferred_gradient_reduction(
        model,  # type: ignore[arg-type]
        is_last_backward=False,
        reshard_after_backward=True,
        scope="routed_experts",
    )
    assert model.last_backward_calls == [False]
    assert model.reshard_after_backward_calls == [True]
    assert model.requires_gradient_sync_calls == []
    assert model.dense_group.reduce_grads is True
    assert model.routed_group.reduce_grads is False
    assert model.dense_group.all_reduce_grads is False
    assert model.routed_group.all_reduce_grads is False

    configure_fsdp_deferred_gradient_reduction(
        model,  # type: ignore[arg-type]
        is_last_backward=True,
        reshard_after_backward=True,
        scope="routed_experts",
    )
    assert model.dense_group.reduce_grads is True
    assert model.routed_group.reduce_grads is True


def test_configure_fsdp_deferred_gradient_reduction_rejects_missing_or_mixed_groups() -> (
    None
):
    for model in (
        _FakeFSDPModel(include_routed=False),
        _FakeFSDPModel(include_routed=True, mixed_group=True),
    ):
        with pytest.raises(ValueError, match="matched no dedicated RoutedExperts"):
            configure_fsdp_deferred_gradient_reduction(
                model,  # type: ignore[arg-type]
                is_last_backward=False,
                reshard_after_backward=True,
                scope="routed_experts",
            )
