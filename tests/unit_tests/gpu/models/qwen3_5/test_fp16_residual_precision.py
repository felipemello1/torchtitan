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
    FP16ResidualPrecisionTransform,
    transform_model_config_,
)
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.linear import Linear
from torchtitan.models.qwen3_5 import build_model_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_out_fp32_linear_cuda_matches_fp32_accum_and_running_grad():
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
    ref = F.linear(x.float(), lin.weight.float(), lin.bias.float())
    torch.testing.assert_close(y, ref, atol=2e-3, rtol=1e-3)

    # First backward allocates weight.grad; second exercises inplace_wgrad_accum addmm.
    for _ in range(2):
        y = lin(x)
        y.square().mean().backward()
    assert (
        x.grad is not None
        and x.grad.dtype == torch.float16
        and torch.isfinite(x.grad).all()
    )
    assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all()
    assert lin.bias.grad is not None and torch.isfinite(lin.bias.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen35_fp16_residual_precision_beats_bf16_and_trains_cleanly(monkeypatch):
    device = torch.device("cuda")
    torch.manual_seed(0)

    def _build(use_transform: bool):
        cfg = build_model_config(
            "debugmodel", parallelism=ParallelismConfig(), attn_backend="varlen"
        )
        for _, ia, _, _ in cfg.traverse(VarlenInnerAttention.Config, recurse=True):
            ia.sdpa_backends = ["FLASH_ATTENTION"]
        if use_transform:
            cfg = transform_model_config_(cfg, [FP16ResidualPrecisionTransform()])
        model = cfg.build().to(device=device)
        model.init_states(buffer_device=device)
        return model

    # Build one fp32 reference model, then copy weights into bf16 and fp16-residual models.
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

    fp16_res_model = _build(use_transform=True)
    _load_with_dtype(fp16_res_model, torch.float16)

    tokens = torch.randint(0, ref_model.config.vocab_size, (256,), device=device)
    positions = torch.arange(256, dtype=torch.int32, device=device)

    orig_chunk_gdn = gdn_module.chunk_gdn
    orig_varlen_attn = attention_module.varlen_attn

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

    with torch.no_grad():
        monkeypatch.setattr(
            gdn_module,
            "chunk_gdn",
            lambda *a, **kw: orig_chunk_gdn(*a, **{**kw, "impl": "reference"}),
        )
        monkeypatch.setattr(attention_module, "varlen_attn", _fp32_varlen)
        monkeypatch.setattr(
            attention_module, "_varlen_attn_dtype", lambda dt: torch.float32
        )
        logits_ref = ref_model(
            tokens, positions, ref_model._get_attention_metadata(positions)
        ).float()
        monkeypatch.undo()
        logits_bf16 = bf16_model(
            tokens, positions, bf16_model._get_attention_metadata(positions)
        ).float()
        logits_fp16_res = fp16_res_model(
            tokens, positions, fp16_res_model._get_attention_metadata(positions)
        )

    assert logits_fp16_res.dtype == torch.float32
    err_bf16 = (logits_bf16 - logits_ref).abs().mean().item()
    err_fp16_res = (logits_fp16_res - logits_ref).abs().mean().item()
    assert (
        err_fp16_res < err_bf16 * 0.25
    ), f"Expected >4x precision win over bf16, got fp16_res={err_fp16_res:.3e} vs bf16={err_bf16:.3e}"

    # Verify scaled training backward produces finite gradients on every parameter.
    fp16_res_model.train()
    fp16_res_model.zero_grad(set_to_none=True)
    logits = fp16_res_model(
        tokens, positions, fp16_res_model._get_attention_metadata(positions)
    )
    loss = F.cross_entropy(logits[:-1], tokens[1:]) * 256.0
    loss.backward()
    for name, param in fp16_res_model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
