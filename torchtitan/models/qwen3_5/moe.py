# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5-specific MoE components."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat

from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    spmd_dense_sp_enabled,
    spmd_mesh_group,
    spmd_sparse_mesh,
)
from torchtitan.models.common.activation import (
    BINARY_ACTIVATION_COMPILE_OPTIONS,
    BinaryActivationFn,
)
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear


class SigmoidGatedFeedForward(DenseFeedForward):
    """Qwen3.5 shared FFN with a per-token sigmoid output gate."""

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        gate: Linear.Config

    def __init__(self, config: Config):
        super().__init__(config)
        if config.w2.bias:
            raise ValueError(
                "SigmoidGatedFeedForward gates w2's input, so w2 must have no bias, "
                f"got bias={config.w2.bias}"
            )
        self.gate = config.gate.build()

    def _gather_shared_input_and_compute_projections(
        self, x_TD: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the shared input once, then compute both input projections."""
        ep_enabled = spmd_sparse_mesh() is not None
        sp_enabled = spmd_dense_sp_enabled()
        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if ep_enabled and tp_group is not None:
            src = spmd.S(0) if sp_enabled else spmd.I
            x_TD = spmd.redistribute(
                x_TD,
                tp_group,
                src=src,
                dst=spmd.R,
                backward_options={"op_dtype": x_TD.dtype},
            )
        return self.w13(x_TD), self.gate(x_TD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # w13, gate, and w2 declare their own remat regions.
        gate_up_T2F, output_gate_T1 = self._gather_shared_input_and_compute_projections(
            x
        )
        remat.recompute_needs_tensor(gate_up_T2F, output_gate_T1)
        return self.w2(
            gated_activation(self.activation_fn, gate_up_T2F, output_gate_T1)
        )


@local_compile(
    "shared_expert_gate",
    is_batch_invariant=True,
    is_bitwise=False,
    options=BINARY_ACTIVATION_COMPILE_OPTIONS,
)
def gated_activation(
    activation_fn: BinaryActivationFn,
    gate_up_T2F: torch.Tensor,
    output_gate_T1: torch.Tensor,
) -> torch.Tensor:
    """Scale the hidden activation by the sigmoid of each token's output gate.

    ``w2`` is linear and has no bias, so gating its input gates its output:

        w2(hidden_TF) * sigmoid(output_gate_T1)    multiplies D values per token
        w2(hidden_TF * sigmoid(output_gate_T1))    multiplies F, e.g. D = 4096, F = 1024
    """
    return activation_fn(gate_up_T2F) * torch.sigmoid(output_gate_T1)


__all__ = ["SigmoidGatedFeedForward"]
