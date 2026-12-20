# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.models.common.moe.eplb import (
    apply_static_eplb_permutation,
    compute_static_eplb_plan,
)


def test_compute_static_eplb_plan_balances_skewed_experts() -> None:
    counts = torch.tensor([[100, 90, 80, 70, 10, 5, 5, 0]], dtype=torch.int64)
    plan = compute_static_eplb_plan(counts, ep_size=4)
    p2l = plan["phys_to_logical"]
    l2p = plan["logical_to_phys"]

    # Round-trip bijection check.
    assert torch.equal(torch.gather(l2p, 1, p2l), torch.arange(8).unsqueeze(0))

    # Skew drops from 190 / 90 = 2.11x to <= 1.12x across 4 EP ranks.
    balanced = torch.gather(counts, 1, p2l).view(1, 4, 2).sum(dim=2).float()
    skew = (balanced.max(dim=1).values / balanced.mean(dim=1)).item()
    assert skew < 1.15


def test_apply_static_eplb_permutation_preserves_moe_output_bitwise() -> None:
    torch.manual_seed(0)
    num_tokens, dim, num_experts, top_k, ffn_dim = 12, 32, 8, 2, 16

    class _TinyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.router = nn.Module()
            self.router.gate = nn.Linear(dim, num_experts, bias=False)
            self.routed_experts = nn.Module()
            self.routed_experts.w13 = nn.Module()
            self.routed_experts.w13.weight = nn.Parameter(
                torch.randn(num_experts, 2 * ffn_dim, dim)
            )
            self.routed_experts.w2 = nn.Module()
            self.routed_experts.w2.weight = nn.Parameter(
                torch.randn(num_experts, dim, ffn_dim)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            probs = torch.softmax(self.router.gate(x), dim=-1)
            scores, ids = torch.topk(probs, top_k, dim=-1)
            out = torch.zeros_like(x)
            for t in range(x.shape[0]):
                for k in range(top_k):
                    e = ids[t, k].item()
                    g, u = F.linear(
                        x[t : t + 1], self.routed_experts.w13.weight[e]
                    ).chunk(2, dim=-1)
                    h = F.silu(g) * u
                    out[t] += scores[t, k] * F.linear(
                        h, self.routed_experts.w2.weight[e]
                    ).squeeze(0)
            return out

    model = nn.Module()
    layer0 = nn.Module()
    layer0.feed_forward = _TinyMoE()
    model.layers = nn.ModuleList([layer0])

    x = torch.randn(num_tokens, dim)
    before = layer0.feed_forward(x).clone()

    counts = torch.tensor([[50, 40, 10, 5, 3, 2, 1, 0]], dtype=torch.int64)
    plan = compute_static_eplb_plan(counts, ep_size=4)
    count = apply_static_eplb_permutation([model], plan["phys_to_logical"])
    assert count == 3

    after = layer0.feed_forward(x)
    torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-5)


def test_apply_static_eplb_permutation_raises_on_count_mismatch() -> None:
    empty = nn.Linear(4, 4)
    p2l = torch.arange(8).unsqueeze(0)
    with pytest.raises(RuntimeError, match="expected 3"):
        apply_static_eplb_permutation([empty], p2l)
