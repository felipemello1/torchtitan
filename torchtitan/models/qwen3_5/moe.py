# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5-specific MoE components."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    spmd_dense_sp_enabled,
    spmd_mesh_group,
    spmd_sparse_mesh,
)
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.async_linear import AsyncColumnParallelLinear


@local_compile("shared_expert_gate_dgrad", is_batch_invariant=True, is_bitwise=True)
def _scalar_gate_dgrad(dy_T1: torch.Tensor, w_1D: torch.Tensor) -> torch.Tensor:
    """Broadcast outer product for N=1 gate dgrad without align-1 GEMM fallback."""
    return dy_T1 * w_1D


class _ScalarGateLinear(torch.autograd.Function):
    """N=1 linear on an SP shard avoiding align-1 backward GEMM fallback.

    Backward ``[T, 1] @ [1, D]`` otherwise falls back to a slow align-1 CUTLASS
    GEMM. Computing ``dy * w`` as a compiled broadcast multiply is bitwise equal
    and skips gathering ``x`` across TP for the scalar gate.
    """

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor,
        *,
        x_shard_m: torch.Tensor,
        weight: torch.Tensor,
        group: dist.ProcessGroup | None,
    ) -> None:
        if group is not None:
            spmd.assert_type(x_shard_m, {group: spmd.S(0)})
            spmd.assert_type(weight, {group: spmd.R})
            spmd.assert_local_type_like(result, x_shard_m, {group: spmd.S(0)})

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_shard_m: torch.Tensor,
        weight: torch.Tensor,
        group: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_shard_m, weight)
        ctx.group = group
        return F.linear(x_shard_m, weight)

    @staticmethod
    def backward(ctx, dy_shard_m: torch.Tensor):  # pyrefly: ignore[bad-override]
        x_shard_m, weight = ctx.saved_tensors
        dx_shard_m = _scalar_gate_dgrad(dy_shard_m, weight)
        dw = torch.mm(dy_shard_m.T, x_shard_m)
        if ctx.group is not None and ctx.group.size() > 1:
            dist.all_reduce(dw, op=dist.ReduceOp.SUM, group=ctx.group)
        return dx_shard_m, dw, None


class SigmoidGatedFeedForward(DenseFeedForward):
    """Qwen3.5 shared FFN with a per-token sigmoid output gate."""

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        gate: Linear.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.gate = config.gate.build()

    def _gather_shared_input_and_compute_projections(
        self, x_TD: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the scalar gate on the SP shard, then compute ``w13``."""
        ep_enabled = spmd_sparse_mesh() is not None
        sp_enabled = spmd_dense_sp_enabled()
        tp_group = spmd_mesh_group(MeshAxisName.TP)

        if (
            ep_enabled
            and sp_enabled
            and tp_group is not None
            and self.gate.bias is None
            and self.gate.weight.shape[0] == 1
        ):
            # Gate on the local S(0) shard: halves gate tokens, avoids the
            # R -> S(0) slice, and lets w13 run AsyncColumnParallelLinear.
            gate_out_T1 = remat.region(
                _ScalarGateLinear.apply,
                self.gate.remat_region_name("linear"),
                recompute=self.gate.remat_should_recompute("linear"),
            )(x_TD, self.gate.weight, tp_group)
            if isinstance(self.w13, AsyncColumnParallelLinear):
                gate_up_T2F = self.w13(x_TD)
            else:
                x_gathered = spmd.redistribute(
                    x_TD,
                    tp_group,
                    src=spmd.S(0),
                    dst=spmd.R,
                    backward_options={"op_dtype": x_TD.dtype},
                )
                gate_up_T2F = self.w13(x_gathered)
            return gate_up_T2F, gate_out_T1

        if ep_enabled and tp_group is not None:
            src = spmd.S(0) if sp_enabled else spmd.I
            x_TD = spmd.redistribute(
                x_TD,
                tp_group,
                src=src,
                dst=spmd.R,
                backward_options={"op_dtype": x_TD.dtype},
            )

        gate_up_T2F = self.w13(x_TD)
        if self.gate.bias is None and self.gate.weight.shape[0] == 1:
            gate_out_T1 = remat.region(
                _ScalarGateLinear.apply,
                self.gate.remat_region_name("linear"),
                recompute=self.gate.remat_should_recompute("linear"),
            )(x_TD, self.gate.weight, None)
        else:
            gate_out_T1 = self.gate(x_TD)
        if ep_enabled and sp_enabled and tp_group is not None:
            # The R -> S(0) slice reads the gate projection output with bare ops.
            remat.recompute_needs_tensor(gate_out_T1)
            gate_out_T1 = spmd.redistribute(
                gate_out_T1,
                tp_group,
                src=spmd.R,
                dst=spmd.S(0),
                backward_options={"op_dtype": gate_out_T1.dtype},
            )
        return gate_up_T2F, gate_out_T1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # w13, gate, and w2 declare their own remat regions.
        gate_up_T2F, gate_out_T1 = self._gather_shared_input_and_compute_projections(x)
        remat.recompute_needs_tensor(gate_up_T2F)
        out_TD = self.w2(self.activation_fn(gate_up_T2F))
        remat.recompute_needs_tensor(out_TD, gate_out_T1)
        return sigmoid_gate(gate_out_T1, out_TD)


@local_compile("shared_expert_gate", is_batch_invariant=True, is_bitwise=False)
def sigmoid_gate(gate_T1: torch.Tensor, out_TD: torch.Tensor) -> torch.Tensor:
    """Scale each token's output by the sigmoid of its gate."""
    return torch.sigmoid(gate_T1) * out_TD


__all__ = ["SigmoidGatedFeedForward"]
