# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn.functional as F

import torchtitan.models.common.attention.attention as attention_module
import torchtitan.models.common.attention.gdn as gdn_module
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    FP16ComputeFP32ResidualTransform,
    transform_model_config_,
)
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.linear import Linear
from torchtitan.models.qwen3_5 import build_model_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_out_fp32_linear_cuda_unrounded_accum_and_running_grad():
    torch.manual_seed(0)
    lin = (
        Linear.Config(
            in_features=64, out_features=48, bias=True, out_dtype=torch.float32
        )
        .build()
        .to(device="cuda", dtype=torch.float16)
    )
    x = torch.randn(128, 64, device="cuda", dtype=torch.float16, requires_grad=True)

    y = lin(x)
    assert y.dtype == torch.float32
    # Proves the fp32 accumulator came back unrounded (not rounded to fp16 and cast back).
    assert not torch.equal(y, y.half().float())
    ref = F.linear(x.float(), lin.weight.float(), lin.bias.float())
    torch.testing.assert_close(y, ref, atol=1e-4, rtol=1e-4)

    # First backward allocates weight.grad; second exercises inplace addmm into weight.grad.
    y.square().mean().backward()
    first_wgrad = lin.weight.grad.clone()
    assert x.grad is not None and x.grad.dtype == torch.float16

    y2 = lin(x)
    y2.square().mean().backward()
    torch.testing.assert_close(lin.weight.grad, 2.0 * first_wgrad, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen35_fp16_compute_fp32_residual_forward_and_scaled_gradients(monkeypatch):
    device = torch.device("cuda")
    torch.manual_seed(0)

    def _build(use_transform: bool):
        cfg = build_model_config(
            "debugmodel", parallelism=ParallelismConfig(), attn_backend="varlen"
        )
        for _, ia, _, _ in cfg.traverse(VarlenInnerAttention.Config, recurse=True):
            ia.sdpa_backends = ["FLASH_ATTENTION"]
        if use_transform:
            cfg = transform_model_config_(cfg, [FP16ComputeFP32ResidualTransform()])
        model = cfg.build().to(device=device)
        model.init_states(buffer_device=device)
        return model

    ref_model = _build(use_transform=False)
    state_fp32 = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    def _load_with_dtype(model, param_dtype: torch.dtype):
        preserved = {name for name, _ in model.named_preserve_dtype_params()}
        with torch.no_grad():
            for name, param in model.named_parameters():
                dt = torch.float32 if name in preserved else param_dtype
                param.data = state_fp32[name].to(device=device, dtype=dt)

    bf16_model = _build(use_transform=False)
    _load_with_dtype(bf16_model, torch.bfloat16)

    fp16_model = _build(use_transform=True)
    _load_with_dtype(fp16_model, torch.float16)

    tokens = torch.randint(0, ref_model.config.vocab_size, (256,), device=device)
    positions = torch.arange(256, dtype=torch.int32, device=device)

    orig_chunk_gdn = gdn_module.chunk_gdn

    def _fp32_varlen(q, k, v, cu_q, cu_k, max_q, max_k, *, scale=None, **kw):
        del cu_q, cu_k, max_q, max_k, kw
        reps = q.shape[1] // k.shape[1]
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            out = F.scaled_dot_product_attention(
                q.float().transpose(0, 1).unsqueeze(0),
                k.float().transpose(0, 1).repeat_interleave(reps, dim=0).unsqueeze(0),
                v.float().transpose(0, 1).repeat_interleave(reps, dim=0).unsqueeze(0),
                is_causal=True,
                scale=scale,
            )
        return out[0].transpose(0, 1).contiguous()

    # 1. Forward accuracy vs fp32 reference.
    monkeypatch.setattr(
        gdn_module,
        "chunk_gdn",
        lambda *a, **kw: orig_chunk_gdn(*a, **{**kw, "impl": "reference"}),
    )
    monkeypatch.setattr(attention_module, "varlen_attn", _fp32_varlen)
    monkeypatch.setattr(
        attention_module, "_varlen_attn_dtype", lambda dt: torch.float32
    )
    ref_model.train()
    ref_model.zero_grad(set_to_none=True)
    logits_ref = ref_model(
        tokens, positions, ref_model._get_attention_metadata(positions)
    ).float()
    # Realistic 8k-token-weighted loss (sum / 8192) to exercise small fp16 gradients.
    ref_loss = F.cross_entropy(logits_ref[:-1], tokens[1:], reduction="sum") / 8192.0
    ref_loss.backward()
    ref_grads = {
        name: p.grad.detach().float().clone()
        for name, p in ref_model.named_parameters()
        if p.grad is not None
    }
    monkeypatch.undo()

    with torch.no_grad():
        logits_bf16 = bf16_model(
            tokens, positions, bf16_model._get_attention_metadata(positions)
        ).float()
        logits_fp16 = fp16_model(
            tokens, positions, fp16_model._get_attention_metadata(positions)
        )

    assert logits_fp16.dtype == torch.float32
    err_bf16 = (logits_bf16 - logits_ref.detach()).abs().mean().item()
    err_fp16 = (logits_fp16 - logits_ref.detach()).abs().mean().item()
    assert (
        err_fp16 < err_bf16 * 0.25
    ), f"Expected >4x precision win over bf16, got fp16={err_fp16:.3e} vs bf16={err_bf16:.3e}"

    # 2. Loss-scaled training gradients match fp32 reference even at 1/8192 token weight.
    loss_scale = 1024.0
    fp16_model.train()
    fp16_model.zero_grad(set_to_none=True)
    logits = fp16_model(
        tokens, positions, fp16_model._get_attention_metadata(positions)
    )
    loss = (
        F.cross_entropy(logits[:-1], tokens[1:], reduction="sum") / 8192.0 * loss_scale
    )
    loss.backward()

    sq_err = 0.0
    sq_ref = 0.0
    for name, param in fp16_model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        unscaled = param.grad.float() / loss_scale
        diff = unscaled - ref_grads[name]
        sq_err += diff.square().sum().item()
        sq_ref += ref_grads[name].square().sum().item()
    rel_grad_err = (sq_err / sq_ref) ** 0.5
    assert (
        rel_grad_err < 5e-3
    ), f"Whole-model relative gradient error {rel_grad_err:.3e} exceeded 5e-3"
