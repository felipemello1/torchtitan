# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field, fields, replace

import torch
import torch_remat as remat

from torchtitan.models.base.module import Module

from torchtitan.models.common.activation import BinaryActivationFn, SwiGLU
from torchtitan.models.common.decoder_sharding import (
    dense_sequence_parallel_placement,
    replicated_state_sharding_config,
)
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
)

# Shape suffix legend:
#   T = token dimensions, D = model dimension, F = feed-forward hidden dimension

__all__ = ["FeedForward", "DenseFeedForward", "compute_ffn_hidden_dim"]


def compute_ffn_hidden_dim(
    dim: int,
    *,
    multiple_of: int = 1,
    ffn_dim_multiplier: float | None = None,
) -> int:
    """Compute the SwiGLU hidden dimension for Llama3/4-style models.

    This applies the 2/3 scaling, optional multiplier, and rounds up to multiple_of.
    """
    hidden_dim = int(2 * 4 * dim / 3)
    if ffn_dim_multiplier is not None:
        hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    return multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)


class FeedForward(Module):
    """Base class for dense and mixture-of-experts feed-forward modules."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        pass


class DenseFeedForward(FeedForward):
    """SwiGLU feed-forward with one physical gate-and-up projection.

    ``w13`` stores the gate and up projections as ``[2, F, D]``. Config takes the
    **final** hidden_dim (no internal 2/3 scaling). Use
    compute_ffn_hidden_dim() for Llama3/4-style dim computation.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        w13: Linear.Config
        w2: Linear.Config
        activation_fn: BinaryActivationFn.Config = field(default_factory=SwiGLU.Config)

        def replicate_across_tp(self) -> "DenseFeedForward.Config":
            """Return this FFN with all weights on every TP rank and no TP collectives.

            The input must be token-sharded over TP (sequence parallelism).

            Example, 8 tokens and TP 2:
                self       each rank: all 8 tokens x half of the hidden units
                returned   each rank: its own 4 tokens x all hidden units
            """
            # If every TP rank saw all tokens, each would compute the full weight
            # gradient, and FSDP would add up TP copies of it.
            sharding = self.sharding_config
            input_shardings = None if sharding is None else sharding.input_shardings
            if input_shardings != {"x": dense_sequence_parallel_placement()}:
                raise ValueError(
                    "Replicating an FFN across TP requires sequence parallelism "
                    "(enable_sequence_parallel=True), so that its input is "
                    f"token-sharded over TP. Got input_shardings={input_shardings}."
                )

            linears = {}
            for name, linear, parent, _ in self.traverse(Linear.Config):
                if parent is not self:
                    raise ValueError(
                        f"Cannot replicate {name!r} across TP: it is not a direct "
                        f"field of {type(self).__qualname__}."
                    )

                if type(linear) not in (
                    Linear.Config,
                    ColumnParallelLinear.Config,
                    RowParallelLinear.Config,
                ):
                    raise ValueError(
                        f"Cannot replicate {name!r} across TP: "
                        f"{type(linear).__qualname__} is not a stock Linear config. "
                        "Replicate it before another transform converts it, or pass "
                        "both transforms to one apply_transforms call."
                    )

                values = {f.name: getattr(linear, f.name) for f in fields(linear)}
                values["sharding_config"] = replicated_state_sharding_config(
                    "weight", "bias"
                )
                linears[name] = Linear.Config(**values)
            return replace(self, **linears)

    def __init__(self, config: Config):
        super().__init__()
        if config.w13.num_linears != 2:
            raise ValueError(
                "DenseFeedForward w13 requires num_linears=2 for gate/up projections"
            )
        self.w13 = config.w13.build()
        self.w2 = config.w2.build()
        self.activation_fn = config.activation_fn.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # w13 and w2 declare their own remat regions.
        gate_up_T2F = self.w13(x)
        remat.recompute_needs_tensor(gate_up_T2F)
        return self.w2(self.activation_fn(gate_up_T2F))
