# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Static expert-parallel load balancing (EPLB) via startup weight permutation.

When router weights are frozen (or slowly varying), permuting every
expert-indexed tensor in each :class:`MoE` module identically along expert
dimension 0 preserves the exact MoE function ``f(x)`` while balancing routed
tokens across EP ranks with zero runtime overhead.

Notes:
- Balance holds for ``ep_size`` and any divisor of ``ep_size`` (e.g. a plan
  built for ``EP=16`` also balances ``EP=4`` inference replicas).
- Checkpoints and exports saved after permutation remain in the permuted layout.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterable

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, distribute_tensor

from torchtitan.models.common.moe.moe import MoE

logger = logging.getLogger(__name__)

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def compute_static_eplb_plan(
    expert_counts: torch.Tensor, *, ep_size: int
) -> torch.Tensor:
    """Build a static longest-processing-time-first (LPT) permutation ``[L, E]``.

    Args:
        expert_counts: ``[num_layers, num_experts]`` routed token counts.
        ep_size: Number of expert-parallel ranks (must divide ``num_experts``).

    Returns:
        ``phys_to_logical`` int64 tensor of shape ``[num_layers, num_experts]``
        where physical slot ``p`` receives old logical expert ``phys_to_logical[l, p]``.

    Example:
        # 1 layer, 4 experts, ep_size=2; counts = [[100, 90, 10, 5]]
        # Default EP loads: rank 0 = 190, rank 1 = 15 (skew = 1.85x)
        # LPT placement:    rank 0 = [0, 3] (105), rank 1 = [1, 2] (100) (skew = 1.02x)
    """
    if expert_counts.ndim != 2:
        raise ValueError(
            "expert_counts must be 2-D [num_layers, num_experts], "
            f"got {tuple(expert_counts.shape)}"
        )
    num_layers, num_experts = expert_counts.shape
    if ep_size <= 0 or num_experts % ep_size != 0:
        raise ValueError(
            f"ep_size={ep_size} must be positive and divide num_experts={num_experts}"
        )

    per_rank = num_experts // ep_size
    phys_to_logical = torch.empty((num_layers, num_experts), dtype=torch.int64)

    for layer in range(num_layers):
        counts = expert_counts[layer].tolist()
        order = sorted(range(num_experts), key=lambda idx: counts[idx], reverse=True)
        rank_loads = [0] * ep_size
        rank_experts: list[list[int]] = [[] for _ in range(ep_size)]
        for logical_expert in order:
            target_rank = min(
                (rank for rank in range(ep_size) if len(rank_experts[rank]) < per_rank),
                key=lambda rank: rank_loads[rank],
            )
            rank_experts[target_rank].append(logical_expert)
            rank_loads[target_rank] += counts[logical_expert]

        for rank in range(ep_size):
            for slot, logical_expert in enumerate(rank_experts[rank]):
                phys_to_logical[layer, rank * per_rank + slot] = logical_expert

    return phys_to_logical


def _validate_permutation(perm: torch.Tensor, *, num_experts: int, layer: int) -> None:
    if perm.ndim != 1 or perm.shape[0] != num_experts:
        raise ValueError(
            f"Layer {layer} EPLB permutation must have shape ({num_experts},), "
            f"got {tuple(perm.shape)}"
        )
    expected = torch.arange(num_experts, dtype=torch.int64, device=perm.device)
    if not torch.equal(perm.to(torch.int64).sort().values, expected):
        raise ValueError(
            f"Layer {layer} EPLB permutation is not a bijection of 0..{num_experts - 1}"
        )


def _permute_dim0_inplace(
    tensor: torch.Tensor,
    perm: torch.Tensor,
    *,
    num_experts: int,
    name: str,
) -> None:
    if isinstance(tensor, DTensor):
        if tensor.shape[0] != num_experts:
            raise ValueError(
                f"Expected dim 0 == {num_experts} for {name}, got {tuple(tensor.shape)}"
            )
        full = tensor.full_tensor()
        permuted = full.index_select(0, perm.to(device=full.device))
        redistributed = distribute_tensor(
            permuted, tensor.device_mesh, tensor.placements
        )
        tensor.to_local().copy_(redistributed.to_local())
        del full, permuted, redistributed
        return

    if tensor.shape[0] != num_experts:
        raise ValueError(
            f"Plain tensor {name} has dim 0 == {tensor.shape[0]}, expected "
            f"{num_experts} (local-sharded non-DTensor storage like FlexShard is "
            "not supported by static EPLB)"
        )
    tensor.copy_(tensor.index_select(0, perm.to(device=tensor.device)))


def apply_static_eplb_permutation(
    model_parts: Iterable[nn.Module], phys_to_logical: torch.Tensor
) -> int:
    """Permute every expert-indexed tensor in each :class:`MoE` module in-place.

    Call once right after a fresh base checkpoint load and before initial weight
    sync. Safe under pipeline parallelism (permutes only layers present on this
    rank) and hybrid models with dense layers.

    Args:
        model_parts: Sharded or local model modules.
        phys_to_logical: ``[num_layers, num_experts]`` bijection where
            ``new[p] = old[phys_to_logical[layer, p]]``.

    Returns:
        Number of MoE layers permuted on this rank.

    Example:
        # layer 0, phys_to_logical[0] = [2, 0, 3, 1]
        # new router.gate.weight[0] = old router.gate.weight[2]
        # new routed_experts.w13.weight[0] = old routed_experts.w13.weight[2]
        # new expert_bias_E[0] = old expert_bias_E[2]
    """
    if phys_to_logical.ndim != 2:
        raise ValueError(
            "phys_to_logical must be 2-D [num_layers, num_experts], "
            f"got {tuple(phys_to_logical.shape)}"
        )

    start_s = time.perf_counter()
    num_plan_layers = phys_to_logical.shape[0]
    layers_permuted = 0

    with torch.no_grad():
        for model_part in model_parts:
            for module_name, module in model_part.named_modules():
                if not isinstance(module, MoE):
                    continue
                if getattr(module.router, "num_expert_groups", None):
                    raise ValueError(
                        f"Static EPLB does not support group-limited routing on "
                        f"{module_name!r} (moving experts across groups alters routing)"
                    )
                match = _LAYER_IDX_RE.search(module_name)
                if match is None:
                    raise ValueError(
                        f"Could not infer global layer index from MoE module name "
                        f"{module_name!r}"
                    )
                layer_idx = int(match.group(1))
                if layer_idx >= num_plan_layers:
                    raise ValueError(
                        f"MoE layer index {layer_idx} exceeds plan rows "
                        f"({num_plan_layers})"
                    )
                num_experts = module.num_experts
                perm = phys_to_logical[layer_idx]
                _validate_permutation(perm, num_experts=num_experts, layer=layer_idx)

                # Router gate weight and optional bias.
                _permute_dim0_inplace(
                    module.router.gate.weight,
                    perm,
                    num_experts=num_experts,
                    name=f"{module_name}.router.gate.weight",
                )
                if module.router.gate.bias is not None:
                    _permute_dim0_inplace(
                        module.router.gate.bias,
                        perm,
                        num_experts=num_experts,
                        name=f"{module_name}.router.gate.bias",
                    )

                # Auxiliary-loss-free load-balancing expert bias buffer.
                if module.expert_bias_E is not None:
                    _permute_dim0_inplace(
                        module.expert_bias_E,
                        perm,
                        num_experts=num_experts,
                        name=f"{module_name}.expert_bias_E",
                    )

                # All routed_experts params and persistent buffers (w13, w2,
                # biases, LoRA).
                for pname, param in module.routed_experts.named_parameters():
                    _permute_dim0_inplace(
                        param,
                        perm,
                        num_experts=num_experts,
                        name=f"{module_name}.routed_experts.{pname}",
                    )
                for bname, buf in module.routed_experts.named_buffers():
                    if (
                        buf is not None
                        and buf.ndim >= 1
                        and buf.shape[0] == num_experts
                    ):
                        _permute_dim0_inplace(
                            buf,
                            perm,
                            num_experts=num_experts,
                            name=f"{module_name}.routed_experts.{bname}",
                        )

                layers_permuted += 1

    if layers_permuted == 0:
        raise RuntimeError(
            "apply_static_eplb_permutation found 0 MoE modules in model_parts"
        )
    logger.info(
        "Applied static EPLB permutation to %d MoE layer(s) in %.2fs",
        layers_permuted,
        time.perf_counter() - start_s,
    )
    return layers_permuted
