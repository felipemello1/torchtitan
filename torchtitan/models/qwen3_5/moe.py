# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5-specific MoE components."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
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
from torchtitan.models.common.linear import ColumnParallelLinear, Linear
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    reject_inplace_wgrad_accum,
)


@local_compile("shared_expert_gate_dgrad", is_batch_invariant=True, is_bitwise=True)
def _scalar_gate_dgrad(dy_T1: torch.Tensor, w_1D: torch.Tensor) -> torch.Tensor:
    """Broadcast outer product for N=1 gate dgrad without align-1 GEMM fallback."""
    return dy_T1 * w_1D


class _ScalarGateLinearFn(torch.autograd.Function):
    """N=1 linear avoiding align-1 backward GEMM fallback.

    Shapes (with sequence shard ``T`` and hidden dim ``D``):

        x_TD   [T, D]   local SP token shard (S(0)@TP) or replicated (R@TP)
        w_1D   [1, D]   replicated gate weight (R@TP)
        y_T1   [T, 1]   F.linear(x_TD, w_1D)
        dx_TD  [T, D]   compiled dy_T1 * w_1D  (skips align-1 [T, 1] @ [1, D] GEMM)
        dw_1D  [1, D]   dy_T1.T @ x_TD  (partial on TP; FSDP2 reduces R@TP grads)
    """

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor,
        *,
        x_TD: torch.Tensor,
        w_1D: torch.Tensor,
    ) -> None:
        expected = spmd.rules.einsum("tk,nk->tn", x_TD, w_1D, linear_in=(0, 1))
        spmd.assert_local_type_like(result, expected)

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_TD: torch.Tensor,
        w_1D: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_TD, w_1D)
        return F.linear(x_TD, w_1D)

    @staticmethod
    def backward(ctx, dy_T1: torch.Tensor):  # pyrefly: ignore[bad-override]
        x_TD, w_1D = ctx.saved_tensors
        dx_TD = _scalar_gate_dgrad(dy_T1, w_1D)
        # Partial across TP when x_TD is S(0)@TP; FSDP2 all-reduces R@TP grads.
        dw_1D = torch.mm(dy_T1.T, x_TD)
        return dx_TD, dw_1D


class ScalarGateLinear(Linear):
    """Bias-free ``out_features=1`` linear avoiding align-1 backward GEMMs."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        inplace_wgrad_accum: bool = False

        def __post_init__(self) -> None:
            if self.out_features != 1 or self.num_linears != 1 or self.bias:
                raise ValueError(
                    "ScalarGateLinear requires out_features=1, num_linears=1, "
                    f"bias=False; got out_features={self.out_features}, "
                    f"num_linears={self.num_linears}, bias={self.bias}"
                )
            reject_inplace_wgrad_accum(
                self, "ScalarGateLinear computes wgrad in its custom backward"
            )

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        del bias
        return _ScalarGateLinearFn.apply(input, weight)


class SigmoidGatedFeedForward(DenseFeedForward):
    """Qwen3.5 shared FFN with a per-token sigmoid output gate."""

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        gate: Linear.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.gate = config.gate.build()

    def _compute_input_projections(
        self, x_TD: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``w13`` and the scalar gate; keep gate on ``S(0)`` under SP."""
        ep_enabled = spmd_sparse_mesh() is not None
        sp_enabled = spmd_dense_sp_enabled()
        tp_group = spmd_mesh_group(MeshAxisName.TP)

        if ep_enabled and sp_enabled and tp_group is not None:
            # Gate runs directly on the local S(0) shard (1/TP rows, no R->S(0)
            # slice). ColumnParallelLinear w13 owns its own all-gather (or async
            # all-gather matmul under AsyncTensorParallelTransform).
            gate_out_T1 = self.gate(x_TD)
            if isinstance(self.w13, ColumnParallelLinear):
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
            x_TD = spmd.redistribute(
                x_TD,
                tp_group,
                src=spmd.I,
                dst=spmd.R,
                backward_options={"op_dtype": x_TD.dtype},
            )
        return self.w13(x_TD), self.gate(x_TD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # w13, gate, and w2 declare their own remat regions.
        gate_up_T2F, gate_out_T1 = self._compute_input_projections(x)
        remat.recompute_needs_tensor(gate_up_T2F)
        out_TD = self.w2(self.activation_fn(gate_up_T2F))
        remat.recompute_needs_tensor(out_TD, gate_out_T1)
        return sigmoid_gate(gate_out_T1, out_TD)


@local_compile("shared_expert_gate", is_batch_invariant=True, is_bitwise=False)
def sigmoid_gate(gate_T1: torch.Tensor, out_TD: torch.Tensor) -> torch.Tensor:
    """Scale each token's output by the sigmoid of its gate."""
    return torch.sigmoid(gate_T1) * out_TD


__all__ = ["ScalarGateLinear", "SigmoidGatedFeedForward"]
