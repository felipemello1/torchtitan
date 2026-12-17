# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import warnings

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.config import DebugConfig, PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    AsyncTensorParallelTransform,
    FP16ComputeFP32ResidualTransform,
    LMHeadFP32OutputTransform,
    LoRATransform,
    transform_model_config_,
)
from torchtitan.config.validation import validate_model_training_config
from torchtitan.experiments.graph_trainer.trainer import GraphTrainingEngine
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan.models.qwen3_5.model import OffsetRMSNorm
from torchtitan.training_engine import TrainingEngine


def test_precision_config_rejects_invalid_fp16_and_loss_scale():
    with pytest.raises(ValueError, match="needs fp32 parameters"):
        PrecisionConfig(dtype="bfloat16", param_dtype="float16")
    with pytest.raises(ValueError, match="loss_scale"):
        PrecisionConfig(loss_scale=0.0)
    with pytest.raises(ValueError, match="loss_scale"):
        PrecisionConfig(loss_scale=float("inf"))


def test_out_fp32_linear_values_and_running_grad_cpu():
    torch.manual_seed(0)
    lin = Linear.Config(
        in_features=16, out_features=12, bias=True, out_dtype=torch.float32
    ).build()
    lin.weight.data = lin.weight.data.half()
    lin.bias.data = lin.bias.data.half()
    x = torch.randn(4, 16, dtype=torch.float16, requires_grad=True)

    y = lin(x)
    assert y.dtype == torch.float32
    ref = F.linear(x.float(), lin.weight.float(), lin.bias.float())
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)

    # First backward initializes weight.grad; second hits CPU in-place accumulation with fp32 grad.
    lin.weight.grad_dtype = torch.float32
    lin.weight.grad = torch.zeros_like(lin.weight, dtype=torch.float32)
    y.square().mean().backward()
    grad_after_one = lin.weight.grad.clone()
    assert x.grad is not None and x.grad.dtype == torch.float16
    assert lin.weight.grad.dtype == torch.float32
    assert lin.bias.grad is not None and lin.bias.grad.dtype == torch.float16

    y2 = lin(x)
    y2.square().mean().backward()
    torch.testing.assert_close(
        lin.weight.grad, 2.0 * grad_after_one, atol=1e-5, rtol=1e-5
    )

    # FP32 input (e.g. lm_head after fp32 final norm) keeps fp32 grad_input.
    lin.zero_grad(set_to_none=True)
    x32 = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    y32 = lin(x32)
    assert y32.dtype == torch.float32
    y32.square().mean().backward()
    assert x32.grad is not None and x32.grad.dtype == torch.float32


def test_out_fp32_linear_torch_compile_fullgraph_cpu():
    lin = Linear.Config(
        in_features=16,
        out_features=12,
        inplace_wgrad_accum=False,
        out_dtype=torch.float32,
    ).build()
    lin.weight.data = lin.weight.data.half()
    x = torch.randn(4, 16, dtype=torch.float16, requires_grad=True)

    compiled = torch.compile(lin, fullgraph=True)
    y = compiled(x)
    assert y.dtype == torch.float32
    y.square().mean().backward()
    assert x.grad is not None and lin.weight.grad is not None


def test_norms_out_dtype_and_mixed_weight_dtype_cpu():
    torch.manual_seed(0)
    rms = RMSNorm.Config(normalized_shape=16, out_dtype=torch.float16).build()
    offset = OffsetRMSNorm.Config(dim=16, out_dtype=torch.float16).build()
    x = torch.randn(3, 16, dtype=torch.float32, requires_grad=True)

    y_rms = rms(x)
    y_off = offset(x)
    assert y_rms.dtype == torch.float16
    assert y_off.dtype == torch.float16
    torch.testing.assert_close(
        y_rms,
        F.rms_norm(x, (16,), rms.weight.float(), rms.eps).half(),
        atol=0.0,
        rtol=0.0,
    )
    (y_rms.float().sum() + y_off.float().sum()).backward()
    assert x.grad is not None and x.grad.dtype == torch.float32

    # out_dtype=None with fp16 input and preserved fp32 weight emits no mismatch warning.
    rms_mixed = RMSNorm.Config(normalized_shape=16).build()
    x16 = torch.randn(3, 16, dtype=torch.float16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y_mixed = rms_mixed(x16)
    assert y_mixed.dtype == torch.float16
    assert not any("Mismatch dtype" in str(w.message) for w in caught)


def test_transform_conflicts_and_rejections():
    cfg = build_model_config("debugmodel", parallelism=ParallelismConfig())
    with pytest.raises(ValueError, match="cannot be combined"):
        transform_model_config_(
            cfg, [FP16ComputeFP32ResidualTransform(), LMHeadFP32OutputTransform()]
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        transform_model_config_(
            cfg,
            [
                FP16ComputeFP32ResidualTransform(),
                AsyncTensorParallelTransform(enable_sequence_parallel=True),
            ],
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        transform_model_config_(
            cfg, [FP16ComputeFP32ResidualTransform(), LoRATransform()]
        )
    cfg_sub = build_model_config("debugmodel", parallelism=ParallelismConfig())
    cfg_sub.lm_head = HiMidLoLinear.Config(
        in_features=cfg_sub.lm_head.in_features,
        out_features=cfg_sub.lm_head.out_features,
    )
    with pytest.raises(ValueError, match="does not return its fp32 accumulator"):
        FP16ComputeFP32ResidualTransform().transform(cfg_sub)
    with pytest.raises(ValueError, match="Decoder.Config"):
        FP16ComputeFP32ResidualTransform().transform(RMSNorm.Config(normalized_shape=8))

    moe_cfg = build_model_config("debugmodel_moe", parallelism=ParallelismConfig())
    with pytest.raises(ValueError, match="GroupedLinear"):
        transform_model_config_(moe_cfg, [FP16ComputeFP32ResidualTransform()])


def test_validation_rejects_bf16_param_dtype_with_fp16_residual_transform():
    cfg = build_model_config("debugmodel", parallelism=ParallelismConfig())
    cfg = transform_model_config_(cfg, [FP16ComputeFP32ResidualTransform()])
    with pytest.raises(ValueError, match="param_dtype='float16'"):
        validate_model_training_config(
            cfg,
            parallelism=ParallelismConfig(),
            training=TrainingConfig(),
            debug=DebugConfig(),
            activation_remat=None,
            max_num_documents=1,
            precision=PrecisionConfig(param_dtype="bfloat16"),
        )
    with pytest.raises(ValueError, match="precision.loss_scale > 1.0"):
        validate_model_training_config(
            cfg,
            parallelism=ParallelismConfig(),
            training=TrainingConfig(),
            debug=DebugConfig(),
            activation_remat=None,
            max_num_documents=1,
            precision=PrecisionConfig(param_dtype="float16", loss_scale=1.0),
        )
    validate_model_training_config(
        cfg,
        parallelism=ParallelismConfig(),
        training=TrainingConfig(),
        debug=DebugConfig(),
        activation_remat=None,
        max_num_documents=1,
        precision=PrecisionConfig(param_dtype="float16", loss_scale=8192.0),
    )


def test_chunked_loss_wrapper_and_engine_loss_scale_cpu():
    torch.manual_seed(0)
    lm_head = torch.nn.Linear(8, 16, bias=False)
    hidden_plain = torch.randn(4, 8, requires_grad=True)
    hidden_scaled = hidden_plain.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 16, (4,))

    wrapper = ChunkedLossWrapper.Config(
        num_chunks=2, loss_fn=CrossEntropyLoss.Config()
    ).build()
    wrapper.set_lm_head(lm_head)

    loss_plain, _ = wrapper(hidden_plain, labels)
    loss_plain.backward()
    head_grad_plain = lm_head.weight.grad.clone()
    hidden_grad_plain = hidden_plain.grad.clone()

    lm_head.zero_grad(set_to_none=True)
    wrapper.loss_scale = 8.0
    loss_scaled, _ = wrapper(hidden_scaled, labels)
    loss_scaled.backward()

    # Returned loss is unscaled; gradients are scaled by exactly 8x (power of two).
    assert torch.equal(loss_scaled.detach(), loss_plain.detach())
    assert torch.equal(lm_head.weight.grad, 8.0 * head_grad_plain)
    assert torch.equal(hidden_scaled.grad, 8.0 * hidden_grad_plain)

    # TrainingEngine._unscale_gradients divides parameter grads back to exact unscaled values.
    fake_engine = SimpleNamespace(
        precision=PrecisionConfig(loss_scale=8.0),
        model_parts=[lm_head],
    )
    TrainingEngine._unscale_gradients(fake_engine)
    assert torch.equal(lm_head.weight.grad, head_grad_plain)

    # Eval under torch.no_grad() returns unscaled loss.
    with torch.no_grad():
        eval_loss, _ = wrapper(hidden_plain.detach(), labels)
    assert torch.equal(eval_loss, loss_plain.detach())

    # GraphTrainingEngine fails loudly on precision.loss_scale != 1.0.
    with pytest.raises(ValueError, match="GraphTrainingEngine"):
        GraphTrainingEngine._initialize_forward_backward(
            SimpleNamespace(precision=PrecisionConfig(loss_scale=8.0))
        )
