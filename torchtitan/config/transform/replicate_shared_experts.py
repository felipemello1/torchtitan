# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model transform that replicates MoE shared experts across TP."""

from torchtitan.models.base.module import Module
from torchtitan.models.common.moe import MoE

from .base import ModelConfigTransform

__all__ = ["ReplicateSharedExpertsTransform"]


class ReplicateSharedExpertsTransform(ModelConfigTransform):
    """Hold all of the shared-expert weights on every TP rank.

    Each TP rank then runs the shared experts on its own tokens, without TP
    collectives. FSDP sums the weight gradients over TP, as it does for norm weights.

    Use it when the weights are much smaller than the activations. Example, bytes per
    TP rank for one Qwen3.5-397B-A17B layer, 65,536 tokens and TP 2:
        without   13 MB of bf16 weights, 4 to 6 activation transfers of 268 MB
                  (6 with full activation recompute)
        with      25 MB of bf16 weights, 1 weight-gradient transfer of 50 MB
    """

    def transform(self, model: Module.Config) -> Module.Config:
        found = False
        for _, moe, _, _ in model.traverse(MoE.Config):
            if moe.shared_experts is not None:
                moe.shared_experts = moe.shared_experts.replicate_across_tp()
                found = True

        if not found:
            raise ValueError(
                "ReplicateSharedExpertsTransform found no MoE with shared experts."
            )
        return model
