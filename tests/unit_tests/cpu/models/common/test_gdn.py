# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from itertools import pairwise

import pytest
import torch

pytest.importorskip("attn_gym")

from attn_gym.linear import recurrent_gdn

from torchtitan.models.common.attention import gdn
from torchtitan.models.common.attention.gdn import _split_in_proj, GDNKernel, InnerGDN


@pytest.mark.parametrize("heads_per_key", [1, 3])
def test_gdn_split_in_proj(heads_per_key: int) -> None:
    # 5 tokens, 2 key heads; at one value head per key head (0.8B, 2B) a, b and gate
    # would be strided views without the split's copies.
    r, T, G = heads_per_key, 5, 2
    q, k = torch.randn(T, G, 4), torch.randn(T, G, 4)
    v, z = torch.randn(T, G, 2 * r), torch.randn(T, G, 2 * r)
    a, b = torch.randn(T, G, r), torch.randn(T, G, r)
    projected_TC = torch.cat([q, k, v, z, a, b], dim=-1).flatten(1)
    outputs = _split_in_proj(projected_TC, [4, 4, 2 * r, 2 * r, r, r], 2)
    mixed_qkv_TC, a_TH, b_TH, gate_THV = outputs
    qkv = torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=-1)
    assert torch.equal(mixed_qkv_TC, qkv)
    assert torch.equal(a_TH, a.flatten(1)) and torch.equal(b_TH, b.flatten(1))
    assert torch.equal(gate_THV, z.reshape(T, G * r, 2))
    assert all(output.is_contiguous() for output in outputs)


def _reference_causal_conv1d(
    x_1TC: torch.Tensor,
    weight_CW: torch.Tensor,
    *,
    activation: str,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention Gym's packed ``causal_conv1d`` (CUDA-only), one sequence at a time."""
    assert activation == "silu"
    num_channels, width = weight_CW.shape
    outputs = []
    for i, (start, end) in enumerate(pairwise(cu_seqlens.tolist())):
        history = (
            x_1TC.new_zeros(width - 1, num_channels)
            if initial_state is None
            else initial_state[i]
        )
        windows_TCW = torch.cat([history, x_1TC[0, start:end]]).unfold(0, width, 1)
        # One addition order for every sequence length, so equal inputs give equal bits.
        outputs.append(
            sum(windows_TCW[..., tap] * weight_CW[:, tap] for tap in range(width))
        )
    return torch.nn.functional.silu(torch.cat(outputs)).unsqueeze(0)


def _reference_chunk_gdn(*inputs, impl, kernel_options, **kwargs):
    """``chunk_gdn`` one token at a time, so a handed-over state changes no bit."""
    return recurrent_gdn(*inputs, impl="reference", **kwargs)


def _reference_l2norm(
    x: torch.Tensor, *, cu_seqlens: torch.Tensor | None
) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _pack(
    groups: list[tuple[int, list[int]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``(prefix length, completion lengths)`` groups with and without sharing.

    Returns the positions of both packings and, for each token of the separate one,
    its row in the shared one. A document or padding has no completions.

    Example: _pack([(2, [1, 2])])
        shared    P0 P1 A0 B0 B1            positions [0, 1, 2, 2, 3]
        separate  P0 P1 A0  P0 P1 B0 B1     positions [0, 1, 2, 0, 1, 2, 3]
                                            rows      [0, 1, 2, 0, 1, 3, 4]
    """
    shared_positions, separate_positions, rows = [], [], []
    num_rows = 0
    for prefix_length, completion_lengths in groups:
        prefix_rows = torch.arange(num_rows, num_rows + prefix_length)
        shared_positions.append(torch.arange(prefix_length))
        num_rows += prefix_length
        for length in completion_lengths or [0]:
            shared_positions.append(torch.arange(prefix_length, prefix_length + length))
            separate_positions.append(torch.arange(prefix_length + length))
            rows += [prefix_rows, torch.arange(num_rows, num_rows + length)]
            num_rows += length
    return torch.cat(shared_positions), torch.cat(separate_positions), torch.cat(rows)


@pytest.mark.parametrize(
    "groups",
    [
        pytest.param([(6, [3, 4])], id="no_padding"),
        pytest.param([(6, [3, 4]), (1, [])], id="one_padding_token"),
        pytest.param([(6, [3, 4]), (8, []), (2, [])], id="padding"),
        pytest.param([(8, []), (2, []), (6, [3, 4])], id="padding_first"),
        # A group shares its prompt minus the last token: 1 token of a 2-token prompt,
        # fewer than the 3 rows of convolution history.
        pytest.param([(1, [3, 4]), (2, [])], id="two_token_prompt"),
        pytest.param([(6, [1, 1, 1]), (2, [])], id="one_token_completions"),
        pytest.param([(6, [3, 4]), (2, [5, 1, 2])], id="two_groups"),
        pytest.param(
            [(5, []), (6, [3, 4]), (7, []), (2, [5, 1, 2]), (4, [2, 3]), (3, [])],
            id="groups_and_documents",
        ),
        pytest.param([(70, [150, 5]), (9, [])], id="long_completion"),
    ],
)
def test_shared_prefixes_match_separate_samples(
    groups: list[tuple[int, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gdn, "causal_conv1d", _reference_causal_conv1d)
    monkeypatch.setattr(gdn, "chunk_gdn", _reference_chunk_gdn)
    monkeypatch.setattr(gdn, "l2norm", _reference_l2norm)
    torch.manual_seed(0)

    shared_positions, separate_positions, rows = _pack(groups)
    config = InnerGDN.Config(conv_kernel_size=4, kernel=GDNKernel.Config())
    inner_gdn = config.build()
    num_tokens = shared_positions.numel()
    num_key_heads, num_value_heads, head_dim = 2, 4, 8
    key_dim, value_dim = num_key_heads * head_dim, num_value_heads * head_dim
    token_inputs = [
        torch.randn(num_tokens, 2 * key_dim + value_dim, requires_grad=True),
        torch.randn(num_tokens, num_value_heads, requires_grad=True),
        torch.randn(num_tokens, num_value_heads, requires_grad=True),
    ]
    weights = [
        torch.randn(key_dim, 1, 4, requires_grad=True),
        torch.randn(key_dim, 1, 4, requires_grad=True),
        torch.randn(value_dim, 1, 4, requires_grad=True),
        torch.randn(num_value_heads, requires_grad=True),
        torch.randn(num_value_heads, requires_grad=True),
    ]
    dims = {"key_head_dim": head_dim, "value_head_dim": head_dim}

    shared_output = inner_gdn(
        *token_inputs,
        *weights,
        **dims,
        attention_metadata=config.build_shared_prefix_attention_metadata(
            shared_positions
        ),
    )[rows]
    separate_output = inner_gdn(
        *(x[rows] for x in token_inputs),
        *weights,
        **dims,
        attention_metadata=config.build_attention_metadata(separate_positions),
    )
    assert torch.equal(shared_output, separate_output)

    # Both are the same function of the inputs, so their gradients agree too.
    grad_output = torch.randn_like(shared_output)
    for shared_grad, separate_grad in zip(
        torch.autograd.grad(shared_output, token_inputs + weights, grad_output),
        torch.autograd.grad(separate_output, token_inputs + weights, grad_output),
        strict=True,
    ):
        torch.testing.assert_close(shared_grad, separate_grad, rtol=1e-4, atol=1e-4)
