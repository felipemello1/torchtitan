# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn as nn

from torchtitan.models.common.activation import Softmax
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe.eplb import (
    apply_static_eplb_permutation,
    compute_static_eplb_plan,
)
from torchtitan.models.common.moe.moe import (
    MoE,
    RoutedExperts,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher


def _build_real_moe(
    *, dim: int = 32, hidden_dim: int = 16, num_experts: int = 8, top_k: int = 2
) -> MoE:
    cfg = MoE.Config(
        num_experts=num_experts,
        load_balance_coeff=1e-3,
        router=TokenChoiceTopKRouter.Config(
            gate=Linear.Config(in_features=dim, out_features=num_experts, bias=True),
            num_experts=num_experts,
            top_k=top_k,
            score_func=Softmax.Config(),
        ),
        routed_experts=RoutedExperts.Config(
            w13=GroupedLinear.Config(
                in_features=dim,
                out_features=hidden_dim,
                group_size=num_experts,
                num_linears=2,
            ),
            w2=GroupedLinear.Config(
                in_features=hidden_dim,
                out_features=dim,
                group_size=num_experts,
            ),
            token_dispatcher=LocalTokenDispatcher.Config(
                num_experts=num_experts, top_k=top_k
            ),
        ),
    )
    return cfg.build()


def test_compute_static_eplb_plan_balances_skewed_experts() -> None:
    counts = torch.tensor([[100, 90, 80, 70, 10, 5, 5, 0]], dtype=torch.int64)
    p2l = compute_static_eplb_plan(counts, ep_size=4)
    assert torch.equal(p2l.sort(dim=1).values, torch.arange(8).unsqueeze(0))

    # Skew drops from 190 / 90 = 2.11x to <= 1.12x across 4 EP ranks.
    balanced = torch.gather(counts, 1, p2l).view(1, 4, 2).sum(dim=2).float()
    skew = (balanced.max(dim=1).values / balanced.mean(dim=1)).item()
    assert skew < 1.15


def test_apply_static_eplb_preserves_real_moe_output_with_expert_bias() -> None:
    torch.manual_seed(0)
    model = nn.Module()
    dense_layer = nn.Module()
    dense_layer.feed_forward = nn.Linear(32, 32)
    moe_layer = nn.Module()
    moe_layer.feed_forward = _build_real_moe(dim=32, hidden_dim=16, num_experts=8)
    assert moe_layer.feed_forward.expert_bias_E is not None
    # Non-zero expert_bias_E and gate.bias catch any partial permutation.
    with torch.no_grad():
        moe_layer.feed_forward.expert_bias_E.copy_(torch.linspace(-0.5, 0.5, 8))
        moe_layer.feed_forward.router.gate.bias.copy_(torch.linspace(-0.3, 0.3, 8))
    # Layer 0 is dense; layer 1 is MoE (verifies dense layers are skipped cleanly).
    model.layers = nn.ModuleList([dense_layer, moe_layer])

    x = torch.randn(12, 32)
    before = moe_layer.feed_forward(x).clone()

    counts = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 1, 1], [50, 40, 10, 5, 3, 2, 1, 0]], dtype=torch.int64
    )
    plan = compute_static_eplb_plan(counts, ep_size=4)
    permuted_layers = apply_static_eplb_permutation([model], plan)
    assert permuted_layers == 1

    after = moe_layer.feed_forward(x)
    torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-5)


def test_apply_static_eplb_rejects_invalid_permutation_and_grouped_router() -> None:
    model = nn.Module()
    layer = nn.Module()
    layer.feed_forward = _build_real_moe(dim=16, hidden_dim=8, num_experts=8)
    model.layers = nn.ModuleList([layer])

    # Duplicate expert id is not a bijection.
    bad_plan = torch.tensor([[0, 0, 2, 3, 4, 5, 6, 7]], dtype=torch.int64)
    with pytest.raises(ValueError, match="bijection"):
        apply_static_eplb_permutation([model], bad_plan)

    # Group-limited router (e.g. DeepSeek-V3) must be rejected.
    layer.feed_forward.router.num_expert_groups = 2
    good_plan = torch.arange(8, dtype=torch.int64).unsqueeze(0)
    with pytest.raises(ValueError, match="group-limited"):
        apply_static_eplb_permutation([model], good_plan)
