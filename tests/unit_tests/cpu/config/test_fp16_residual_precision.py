# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    FP16ResidualPrecisionTransform,
    LMHeadFP32OutputTransform,
    transform_model_config_,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan.models.qwen3_5.model import OffsetRMSNorm


def test_precision_config_accepts_float16_param_dtype():
    cfg = PrecisionConfig(param_dtype="float16")
    assert cfg.param_dtype == "float16"


def test_out_fp32_linear_forward_and_backward_cpu():
    lin = Linear.Config(
        in_features=16, out_features=12, bias=True, out_dtype=torch.float32
    ).build()
    lin.weight.data = lin.weight.data.half()
    lin.bias.data = lin.bias.data.half()
    x = torch.randn(4, 16, dtype=torch.float16, requires_grad=True)

    y = lin(x)
    assert y.dtype == torch.float32
    y.square().mean().backward()
    assert x.grad is not None and x.grad.dtype == torch.float16
    assert lin.weight.grad is not None and lin.weight.grad.dtype == torch.float16
    assert lin.bias.grad is not None and lin.bias.grad.dtype == torch.float16

    # FP32 input (e.g. lm_head after fp32 final norm) preserves fp32 grad_input.
    lin.zero_grad(set_to_none=True)
    x32 = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    y32 = lin(x32)
    assert y32.dtype == torch.float32
    y32.square().mean().backward()
    assert x32.grad is not None and x32.grad.dtype == torch.float32


def test_norms_out_dtype_cpu():
    rms = RMSNorm.Config(normalized_shape=16, out_dtype=torch.float16).build()
    offset = OffsetRMSNorm.Config(dim=16, out_dtype=torch.float16).build()
    x = torch.randn(3, 16, dtype=torch.float32, requires_grad=True)

    y_rms = rms(x)
    y_off = offset(x)
    assert y_rms.dtype == torch.float16
    assert y_off.dtype == torch.float16
    (y_rms.float().sum() + y_off.float().sum()).backward()
    assert x.grad is not None and x.grad.dtype == torch.float32


def test_fp16_residual_precision_transform_qwen35():
    cfg = build_model_config("debugmodel", parallelism=ParallelismConfig())
    cfg = transform_model_config_(cfg, [FP16ResidualPrecisionTransform(fp32_conv=True)])

    assert cfg.residual_dtype == torch.float32
    assert cfg.lm_head.out_dtype == torch.float32
    assert cfg.norm.out_dtype is None
    assert "weight" in cfg.norm.preserve_dtype_params

    for layer in cfg.layers:
        assert layer.attention_norm.out_dtype == torch.float16
        assert layer.ffn_norm.out_dtype == torch.float16
        assert "weight" in layer.attention_norm.preserve_dtype_params
        assert "weight" in layer.ffn_norm.preserve_dtype_params
        assert layer.feed_forward.w2.out_dtype == torch.float32
        assert layer.feed_forward.w13.out_dtype is None
        if hasattr(layer.attention, "wo"):
            assert layer.attention.wo.out_dtype == torch.float32
            assert layer.attention.wq.out_dtype is None
        else:
            assert layer.attention.out_proj.out_dtype == torch.float32
            assert layer.attention.in_proj.out_dtype is None
            assert "weight" in layer.attention.conv_q.preserve_dtype_params
            assert "weight" in layer.attention.conv_k.preserve_dtype_params
            assert "weight" in layer.attention.conv_v.preserve_dtype_params


def test_fp16_residual_precision_composes_with_lm_head_fp32():
    cfg = build_model_config("debugmodel", parallelism=ParallelismConfig())
    cfg = transform_model_config_(
        cfg, [FP16ResidualPrecisionTransform(), LMHeadFP32OutputTransform()]
    )
    assert cfg.residual_dtype == torch.float32
    assert type(cfg.lm_head).__qualname__ == "HiMidLoLinear.Config"


def test_fp16_residual_precision_rejects_non_decoder():
    with pytest.raises(ValueError, match="Decoder.Config"):
        FP16ResidualPrecisionTransform().transform(RMSNorm.Config(normalized_shape=8))
