# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn as nn
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.rl.trainer.losses.dapo import DAPOLoss
from torchtitan.rl.trainer.losses.policy_gradient import ScoredTokens
from torchtitan.rl.trainer.training_batch_builder import TrainingMicrobatch


def _make_inputs(
    *,
    num_tokens: int = 32,
    dim: int = 16,
    vocab: int = 64,
    seed: int = 7,
):
    rng = torch.Generator().manual_seed(seed)
    lm_head = nn.Linear(dim, vocab, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(torch.randn(vocab, dim, generator=rng) * 0.2)
    hidden = torch.randn(num_tokens, dim, generator=rng)
    labels = torch.randint(0, vocab, (num_tokens,), generator=rng)
    loss_mask = torch.zeros(num_tokens, dtype=torch.bool)
    loss_mask[[3, 5, 9, 14, 18, 22, 27, 30]] = True
    positions = torch.cat(
        [
            torch.arange(num_tokens // 2, dtype=torch.int64),
            torch.arange(num_tokens // 2, dtype=torch.int64),
        ]
    )
    with torch.no_grad():
        logits = lm_head(hidden)
        logprobs = (
            torch.log_softmax(logits, dim=-1)
            .gather(-1, labels.unsqueeze(-1))
            .squeeze(-1)
        )
    # Seq 1 matches trainer logprobs (ratio=1.0, inside [0.999, 1.002]).
    # Seq 2 is shifted by -0.05 (ratio=exp(+0.05)=1.051, outside [0.999, 1.002]).
    gen_logprobs = logprobs.clone()
    gen_logprobs[num_tokens // 2 :] -= 0.05
    advantages = torch.linspace(-1.0, 1.0, num_tokens)
    microbatch = TrainingMicrobatch(
        input=labels.clone(),
        labels=labels,
        positions=positions,
        padding_mask=torch.zeros(num_tokens, dtype=torch.bool),
        loss_token_counts=loss_mask.sum(),
        routing_token_counts=torch.tensor([num_tokens], dtype=torch.int64),
        generator_logprobs=gen_logprobs,
        temperature=torch.ones(num_tokens),
        loss_mask=loss_mask,
        advantages=advantages,
    )
    return lm_head, hidden, labels, microbatch.as_input_dict()["loss_kwargs"]


def test_seq_mask_tis_drops_off_policy_sequences_without_diluting_metrics() -> None:
    lm_head, hidden, labels, loss_inputs = _make_inputs()
    global_loss_tokens = loss_inputs["loss_mask"].sum().float().unsqueeze(0)

    def run_variant(*, apply_mask: bool):
        h = hidden.clone().requires_grad_(True)
        head = nn.Linear(lm_head.in_features, lm_head.out_features, bias=False)
        with torch.no_grad():
            head.weight.copy_(lm_head.weight)
        wrapper = ChunkedLossWrapper.Config(
            num_chunks=4,
            seq_mask_tis_bounds=(0.999, 1.002),
            seq_logprob_error_threshold=2.0,
            seq_mask_tis_apply=apply_mask,
            loss_fn=DAPOLoss.Config(
                ratio_clip_low=0.2,
                ratio_clip_high=0.28,
                force_on_policy_ratio=True,
                use_importance_sampling_correction=True,
            ),
        ).build()
        wrapper.set_lm_head(head)
        loss, metrics = wrapper(
            h,
            labels,
            global_loss_token_counts=global_loss_tokens,
            **loss_inputs,
        )
        loss.backward()
        return loss.detach(), h.grad.detach(), head.weight.grad.detach(), metrics

    _, hgrad_masked, _, metrics_masked = run_variant(apply_mask=True)
    _, hgrad_diag, _, metrics_diag = run_variant(apply_mask=False)

    # Half of loss tokens (seq 2: 4 of 8) are masked out.
    assert (
        abs(metrics_masked["loss/seq_mask_tis_masked_token_frac"].item() - 0.5) < 1e-6
    )
    assert abs(metrics_diag["loss/seq_mask_tis_masked_token_frac"].item() - 0.5) < 1e-6
    # Masked sequence gets zero hidden gradient when applied, nonzero in diagnostic mode.
    assert hgrad_masked[16:].abs().max().item() == 0.0
    assert hgrad_diag[16:].abs().max().item() > 0.0
    # Diagnostic metrics (ratio_mean, logprob_diff) are not diluted by masking.
    assert torch.allclose(
        metrics_masked["loss/ratio_mean"], metrics_diag["loss/ratio_mean"], atol=1e-6
    )
    assert torch.allclose(
        metrics_masked["bit_wise/logprob_diff/mean"],
        metrics_diag["bit_wise/logprob_diff/mean"],
        atol=1e-6,
    )


def test_seq_logprob_error_threshold_uses_per_sequence_mean_exp_abs_error() -> None:
    num_tokens = 256
    lm_head, hidden, labels, _ = _make_inputs(num_tokens=num_tokens, seed=11)
    with torch.no_grad():
        logprobs = (
            torch.log_softmax(lm_head(hidden), dim=-1)
            .gather(-1, labels.unsqueeze(-1))
            .squeeze(-1)
        )
    # Shift one outlier token and balance the remaining 255 so geo_mean == 1.0:
    #   |Δ|=5.0 -> mean(exp(|Δ|)) = (255*exp(5/255) + exp(5)) / 256 = 1.595 <= 2.0 (kept)
    #   |Δ|=6.0 -> mean(exp(|Δ|)) = (255*exp(6/255) + exp(6)) / 256 = 2.596 >  2.0 (dropped)
    gen_keep = logprobs.clone()
    gen_keep[0] -= 5.0
    gen_keep[1:] += 5.0 / 255.0
    gen_drop = logprobs.clone()
    gen_drop[0] -= 6.0
    gen_drop[1:] += 6.0 / 255.0

    for gen_lp, expected_masked in [(gen_keep, 0.0), (gen_drop, 1.0)]:
        wrapper = ChunkedLossWrapper.Config(
            num_chunks=4,
            seq_mask_tis_bounds=(0.99, 1.01),
            seq_logprob_error_threshold=2.0,
            loss_fn=DAPOLoss.Config(
                force_on_policy_ratio=True, use_importance_sampling_correction=True
            ),
        ).build()
        wrapper.set_lm_head(lm_head)
        _, metrics = wrapper(
            hidden.clone().requires_grad_(True),
            labels,
            global_loss_token_counts=torch.tensor([float(num_tokens)]),
            loss_mask=torch.ones(num_tokens, dtype=torch.bool),
            generator_logprobs=gen_lp,
            advantages=torch.ones(num_tokens),
            temperature=torch.ones(num_tokens),
            sequence_ids=torch.ones(num_tokens, dtype=torch.int32),
        )
        assert (
            abs(metrics["loss/seq_mask_tis_masked_token_frac"].item() - expected_masked)
            < 1e-6
        )


def test_seq_mask_tis_validation_and_guards() -> None:
    with pytest.raises(ValueError, match="force_on_policy_ratio"):
        DAPOLoss.Config(use_importance_sampling_correction=True)
    with pytest.raises(ValueError, match="seq_mask_tis_bounds"):
        ChunkedLossWrapper.Config(seq_mask_tis_bounds=(1.01, 0.99))
    with pytest.raises(ValueError, match="seq_mask_tis_bounds"):
        ChunkedLossWrapper.Config(seq_logprob_error_threshold=2.0)

    lm_head, hidden, labels, loss_inputs = _make_inputs()
    wrapper = ChunkedLossWrapper.Config(
        num_chunks=4,
        seq_mask_tis_bounds=(0.999, 1.002),
        loss_fn=DAPOLoss.Config(force_on_policy_ratio=True),
    ).build()
    wrapper.set_lm_head(lm_head)

    missing_seq = dict(loss_inputs)
    missing_seq.pop("sequence_ids")
    with pytest.raises(ValueError, match="sequence_ids"):
        wrapper(hidden, labels, **missing_seq)

    with_kept = dict(loss_inputs)
    with_kept["generator_kept_token_ids"] = torch.zeros((32, 2), dtype=torch.int64)
    with pytest.raises(ValueError, match="kept-set"):
        wrapper(hidden, labels, **with_kept)


def test_dapo_force_on_policy_ratio_with_is_correction_gradient() -> None:
    loss_fn = DAPOLoss.Config(
        ratio_clip_low=0.2,
        ratio_clip_high=0.28,
        force_on_policy_ratio=True,
        use_importance_sampling_correction=True,
    ).build()
    trainer_lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    gen_lp = torch.tensor([-1.1, -1.8])
    ratio = (trainer_lp - gen_lp).exp()
    adv = torch.tensor([2.0, -0.5])
    tokens = ScoredTokens(
        trainer_logprobs=trainer_lp,
        generator_logprobs=gen_lp,
        ratio=ratio,
        advantages=adv,
    )
    per_tok = loss_fn.token_loss(tokens)
    per_tok.sum().backward()
    expected_grad = -(ratio.detach() * adv)
    assert torch.allclose(trainer_lp.grad, expected_grad, atol=1e-6)
