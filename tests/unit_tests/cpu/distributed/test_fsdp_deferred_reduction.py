# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, fully_shard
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


class _MoEBlock(nn.Module):
    def __init__(self, *, include_routed: bool = True) -> None:
        super().__init__()
        self.dense = nn.Linear(4, 4, bias=False)
        self.routed = _TinyRoutedExperts() if include_routed else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dense(x)
        if self.routed is not None:
            out = out + self.routed.proj(x)
        return out


@pytest.fixture()
def fake_pg() -> Iterator[tuple[DeviceMesh, DeviceMesh]]:
    assert not dist.is_initialized(), "test requires a clean process group"
    store = FakeStore()
    dist.init_process_group(backend="fake", rank=0, world_size=4, store=store)
    try:
        dp_mesh = DeviceMesh("cpu", [0, 1, 2, 3], mesh_dim_names=("dp",))
        edp_mesh = DeviceMesh("cpu", [[0, 1], [2, 3]], mesh_dim_names=("edp", "ep"))[
            "edp"
        ]
        yield dp_mesh, edp_mesh
    finally:
        dist.destroy_process_group()


def _shard_moe_block(
    block: _MoEBlock,
    dp_mesh: DeviceMesh,
    edp_mesh: DeviceMesh,
    *,
    dedicated_routed_group: bool,
) -> None:
    if not dedicated_routed_group or block.routed is None:
        fully_shard(block, mesh=dp_mesh, reshard_after_forward=True)
        return
    dp_info = _get_mesh_info(dp_mesh, None)
    edp_info = _get_mesh_info(edp_mesh, None)
    routed_params = set(block.routed.parameters())
    fully_shard(
        block,
        mesh=dp_mesh,
        reshard_after_forward=True,
        shard_placement_fn=lambda p: ShardPlacementResult(
            Shard(0), edp_info if p in routed_params else dp_info
        ),
    )


def test_storage_sharding_config_rejects_invalid_defer_options() -> None:
    with pytest.raises(ValueError, match="defer_gradient_reduction_scope"):
        FullyShardConfig(
            defer_gradient_reduction=True,
            defer_gradient_reduction_scope="dense",  # type: ignore[arg-type]
        )

    with pytest.raises(
        ValueError, match="defer_gradient_reduction=True.*routed_experts"
    ):
        FullyShardConfig(defer_gradient_reduction_scope="routed_experts")

    with pytest.raises(ValueError, match="defer_gradient_reduction=True.*True"):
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


def test_configure_fsdp_deferred_gradient_reduction_all_scope(
    fake_pg: tuple[DeviceMesh, DeviceMesh],
) -> None:
    dp_mesh, edp_mesh = fake_pg
    block = _MoEBlock()
    _shard_moe_block(block, dp_mesh, edp_mesh, dedicated_routed_group=True)
    root = nn.Sequential(block)
    fully_shard(root, mesh=dp_mesh, reshard_after_forward=True)
    assert isinstance(root, FSDPModule) and isinstance(block, FSDPModule)
    groups = block._get_fsdp_state()._fsdp_param_groups

    configure_fsdp_deferred_gradient_reduction(
        root,
        is_last_backward=False,
        reshard_after_backward_when_deferring=False,
        scope="all",
    )
    assert all(g.reduce_grads is False for g in groups)
    assert all(g.reshard_after_backward is False for g in groups)

    configure_fsdp_deferred_gradient_reduction(
        root,
        is_last_backward=False,
        reshard_after_backward_when_deferring=True,
        scope="all",
    )
    assert all(g.reduce_grads is False for g in groups)
    assert all(g.reshard_after_backward is True for g in groups)

    configure_fsdp_deferred_gradient_reduction(
        root,
        is_last_backward=True,
        reshard_after_backward_when_deferring=False,
        scope="all",
    )
    assert all(g.reduce_grads is True for g in groups)
    assert all(g.reshard_after_backward is True for g in groups)


def test_configure_fsdp_deferred_gradient_reduction_routed_experts_only(
    fake_pg: tuple[DeviceMesh, DeviceMesh],
) -> None:
    dp_mesh, edp_mesh = fake_pg
    block = _MoEBlock()
    assert block.routed is not None
    _shard_moe_block(block, dp_mesh, edp_mesh, dedicated_routed_group=True)
    root = nn.Sequential(block)
    fully_shard(root, mesh=dp_mesh, reshard_after_forward=True)
    assert isinstance(root, FSDPModule) and isinstance(block, FSDPModule)

    groups = block._get_fsdp_state()._fsdp_param_groups
    assert len(groups) == 2
    routed_modules = set(block.routed.modules())
    # Real HSDP sets all_reduce_grads=True by default; verify selective deferral preserves it.
    for g in groups:
        g.all_reduce_grads = True

    configure_fsdp_deferred_gradient_reduction(
        root,
        is_last_backward=False,
        reshard_after_backward_when_deferring=True,
        scope="routed_experts",
    )
    for g in groups:
        is_routed = g.fsdp_params[0]._module_info.module in routed_modules
        assert g.reduce_grads is (not is_routed)
        assert g.all_reduce_grads is True
        assert g.reshard_after_backward is True

    configure_fsdp_deferred_gradient_reduction(
        root,
        is_last_backward=True,
        reshard_after_backward_when_deferring=True,
        scope="routed_experts",
    )
    assert all(g.reduce_grads is True for g in groups)
    assert all(g.all_reduce_grads is True for g in groups)


def test_configure_fsdp_deferred_gradient_reduction_rejects_missing_and_mixed(
    fake_pg: tuple[DeviceMesh, DeviceMesh],
) -> None:
    dp_mesh, edp_mesh = fake_pg

    # 1. Dense-only model: no RoutedExperts groups exist.
    dense_block = _MoEBlock(include_routed=False)
    _shard_moe_block(dense_block, dp_mesh, edp_mesh, dedicated_routed_group=False)
    dense_root = nn.Sequential(dense_block)
    fully_shard(dense_root, mesh=dp_mesh, reshard_after_forward=True)
    assert isinstance(dense_root, FSDPModule)
    with pytest.raises(ValueError, match="matched no dedicated RoutedExperts"):
        configure_fsdp_deferred_gradient_reduction(
            dense_root,
            is_last_backward=False,
            reshard_after_backward_when_deferring=True,
            scope="routed_experts",
        )

    # 2. Mixed + dedicated blocks: must fail fast naming both routed and non-routed params.
    dedicated = _MoEBlock(include_routed=True)
    mixed = _MoEBlock(include_routed=True)
    _shard_moe_block(dedicated, dp_mesh, edp_mesh, dedicated_routed_group=True)
    _shard_moe_block(mixed, dp_mesh, edp_mesh, dedicated_routed_group=False)
    mixed_root = nn.Sequential(dedicated, mixed)
    fully_shard(mixed_root, mesh=dp_mesh, reshard_after_forward=True)
    assert isinstance(mixed_root, FSDPModule)
    with pytest.raises(
        ValueError, match="found mixed group with routed=.*proj.*non-routed=.*dense"
    ):
        configure_fsdp_deferred_gradient_reduction(
            mixed_root,
            is_last_backward=False,
            reshard_after_backward_when_deferring=True,
            scope="routed_experts",
        )
