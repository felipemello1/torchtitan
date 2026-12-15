# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from torchtitan.components.loss import ChunkedLossWrapper, divide_token_sum_metrics
from torchtitan.rl.trainer.losses.dapo import DAPOLoss
from torchtitan.rl.trainer.training_batch_builder import TrainingMicrobatch


def test_seq_mask_tis_sum_then_scale_matches_skip_non_loss_tokens_and_streaming() -> (
    None
):
    """Under #5728 sum-then-scale, seq-mask-tis + skip_non_loss_tokens returns raw
    dropped-token sums that divide_token_sum_metrics normalizes identically across
    whole-step and 2-call streamed execution."""
    rng = torch.Generator().manual_seed(7)
    num_tokens, dim, vocab = 32, 16, 64
    lm_head = nn.Linear(dim, vocab, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(torch.randn(vocab, dim, generator=rng) * 0.2)
    hidden = torch.randn(num_tokens, dim, generator=rng)
    labels = torch.randint(0, vocab, (num_tokens,), generator=rng)
    loss_mask = torch.zeros(num_tokens, dtype=torch.bool)
    loss_mask[[3, 5, 9, 14, 18, 22, 27, 30]] = True
    positions = torch.cat(
        [torch.arange(16, dtype=torch.int64), torch.arange(16, dtype=torch.int64)]
    )
    with torch.no_grad():
        logprobs = (
            torch.log_softmax(lm_head(hidden), dim=-1)
            .gather(-1, labels.unsqueeze(-1))
            .squeeze(-1)
        )
    gen_logprobs = logprobs.clone()
    gen_logprobs[16:] -= 0.05  # seq 2 off-policy (ratio=1.051 > 1.002)
    mb = TrainingMicrobatch(
        input=labels.clone(),
        labels=labels,
        positions=positions,
        padding_mask=torch.zeros(num_tokens, dtype=torch.bool),
        loss_token_count=loss_mask.sum(),
        routing_token_counts=torch.tensor([num_tokens], dtype=torch.int64),
        generator_logprobs=gen_logprobs,
        temperature=torch.ones(num_tokens),
        loss_mask=loss_mask,
        advantages=torch.linspace(-1.0, 1.0, num_tokens),
    )
    loss_kwargs = mb.as_input_dict()["loss_kwargs"]

    def run_variant(*, skip: bool):
        h = hidden.clone().requires_grad_(True)
        head = nn.Linear(dim, vocab, bias=False)
        with torch.no_grad():
            head.weight.copy_(lm_head.weight)
        wrapper = ChunkedLossWrapper.Config(
            num_chunks=4,
            skip_non_loss_tokens=skip,
            seq_mask_tis_bounds=(0.999, 1.002),
            seq_logprob_error_threshold=2.0,
            loss_fn=DAPOLoss.Config(
                force_on_policy_ratio=True, use_importance_sampling_correction=True
            ),
        ).build()
        wrapper.set_lm_head(head)
        loss, metrics = wrapper(h, labels, **loss_kwargs)
        loss.backward()
        normed = divide_token_sum_metrics(
            {k: float(v.item()) for k, v in metrics.items()}, num_loss_tokens=8
        )
        return loss.detach(), h.grad.detach(), head.weight.grad.detach(), normed

    l_full, hg_full, wg_full, m_full = run_variant(skip=False)
    l_skip, hg_skip, wg_skip, m_skip = run_variant(skip=True)
    assert abs(m_full["loss/seq_mask_tis_masked_token_frac"] - 0.5) < 1e-6
    assert abs(m_skip["loss/seq_mask_tis_masked_token_frac"] - 0.5) < 1e-6
    assert hg_full[16:].abs().max().item() == 0.0
    assert hg_skip[16:].abs().max().item() == 0.0
    assert torch.allclose(l_full, l_skip, atol=1e-6, rtol=1e-6)
    assert torch.allclose(hg_full, hg_skip, atol=1e-6, rtol=1e-6)
    assert torch.allclose(wg_full, wg_skip, atol=1e-6, rtol=1e-6)
