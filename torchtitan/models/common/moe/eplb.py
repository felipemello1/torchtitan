# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Static expert-parallel load balancing (EPLB) via startup weight permutation.

When router weights are frozen (or slowly varying), permuting ``router.gate``,
``routed_experts.w13``, and ``routed_experts.w2`` identically along expert
dimension 0 preserves the exact MoE function ``f(x)`` while balancing routed
tokens across EP ranks with zero runtime overhead.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterable

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, distribute_tensor

logger = logging.getLogger(__name__)

_EXPERT_PARAM_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.feed_forward\."
    r"(router\.gate\.weight|routed_experts\.w13\.weight|routed_experts\.w2\.weight)$"
)


def compute_static_eplb_plan(
    expert_counts: torch.Tensor, *, ep_size: int
) -> dict[str, torch.Tensor]:
    """Build a static LPT expert-to-rank permutation from ``[L, E]`` token counts.

    Args:
        expert_counts: ``[num_layers, num_experts]`` routed token counts.
        ep_size: Number of expert-parallel ranks (must divide ``num_experts``).

    Returns:
        Dict holding ``logical_to_phys`` and ``phys_to_logical`` int64 tensors
        of shape ``[num_layers, num_experts]``.

    Example:
        # 1 layer, 4 experts, ep_size=2; counts = [[100, 90, 10, 5]]
        # Default EP loads: rank 0 = 190, rank 1 = 15 (skew = 1.85x)
        # LPT placement:    rank 0 = [0, 3] (105), rank 1 = [1, 2] (100) (skew = 1.02x)
    """
    if expert_counts.ndim != 2:
        raise ValueError(
            f"expert_counts must be 2-D [num_layers, num_experts], got {tuple(expert_counts.shape)}"
        )
    num_layers, num_experts = expert_counts.shape
    if ep_size <= 0 or num_experts % ep_size != 0:
        raise ValueError(
            f"ep_size={ep_size} must be positive and divide num_experts={num_experts}"
        )

    per_rank = num_experts // ep_size
    logical_to_phys = torch.empty((num_layers, num_experts), dtype=torch.int64)
    phys_to_logical = torch.empty((num_layers, num_experts), dtype=torch.int64)

    for layer in range(num_layers):
        counts = expert_counts[layer].tolist()
        order = sorted(range(num_experts), key=lambda idx: counts[idx], reverse=True)
        rank_loads = [0] * ep_size
        rank_experts: list[list[int]] = [[] for _ in range(ep_size)]
        for logical_expert in order:
            target_rank = min(
                (r for r in range(ep_size) if len(rank_experts[r]) < per_rank),
                key=lambda r: rank_loads[r],
            )
            rank_experts[target_rank].append(logical_expert)
            rank_loads[target_rank] += counts[logical_expert]

        for rank in range(ep_size):
            for slot, logical_expert in enumerate(rank_experts[rank]):
                phys_expert = rank * per_rank + slot
                logical_to_phys[layer, logical_expert] = phys_expert
                phys_to_logical[layer, phys_expert] = logical_expert

    return {
        "logical_to_phys": logical_to_phys,
        "phys_to_logical": phys_to_logical,
    }


def apply_static_eplb_permutation(
    model_parts: Iterable[nn.Module], phys_to_logical: torch.Tensor
) -> int:
    """Permute ``router.gate``, ``routed_experts.w13``, and ``w2`` in-place.

    Call once right after checkpoint load and before initial weight sync so
    both trainer and inference replicas share the balanced physical layout.

    Args:
        model_parts: Sharded or local model modules.
        phys_to_logical: ``[num_layers, num_experts]`` permutation where
            ``new[p] = old[phys_to_logical[layer, p]]``.

    Returns:
        Number of parameters permuted (``3 * num_layers`` for dense MoE stacks).
    """
    if phys_to_logical.ndim != 2:
        raise ValueError(
            "phys_to_logical must be 2-D [num_layers, num_experts], "
            f"got {tuple(phys_to_logical.shape)}"
        )

    t0 = time.perf_counter()
    permuted_count = 0
    with torch.no_grad():
        for model_part in model_parts:
            for name, param in model_part.named_parameters():
                match = _EXPERT_PARAM_RE.search(name)
                if match is None:
                    continue
                layer_idx = int(match.group(1))
                perm = phys_to_logical[layer_idx]
                if isinstance(param, DTensor):
                    full = param.full_tensor()
                    perm_dev = perm.to(device=full.device)
                    permuted = full.index_select(0, perm_dev).contiguous()
                    new_dt = distribute_tensor(
                        permuted, param.device_mesh, param.placements
                    )
                    param.to_local().copy_(new_dt.to_local())
                    del full, permuted, new_dt
                else:
                    perm_dev = perm.to(device=param.device)
                    param.copy_(param.index_select(0, perm_dev))
                permuted_count += 1

    expected = 3 * phys_to_logical.shape[0]
    if permuted_count != expected:
        raise RuntimeError(
            f"Static EPLB permuted {permuted_count} params, expected {expected} "
            "(router.gate.weight + routed_experts.w13.weight + routed_experts.w2.weight)"
        )
    logger.info(
        "Applied static EPLB permutation to %d parameters in %.2fs",
        permuted_count,
        time.perf_counter() - t0,
    )
    return permuted_count
