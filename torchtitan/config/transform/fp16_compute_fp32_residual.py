# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model transform for fp16 compute with an fp32 residual stream."""

from dataclasses import dataclass

import torch

from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    GroupedLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.norm import GatedRMSNorm

from .base import ModelConfigTransform

__all__ = ["FP16ComputeFP32ResidualTransform"]

_RESIDUAL_PROJ_NAMES = frozenset({"wo", "out_proj", "w2"})
_STOCK_LINEAR_CONFIGS = (
    Linear.Config,
    ColumnParallelLinear.Config,
    RowParallelLinear.Config,
)


def _preserve_param(config, param_name: str) -> None:
    if param_name not in config.preserve_dtype_params:
        config.preserve_dtype_params = (*config.preserve_dtype_params, param_name)


@dataclass(kw_only=True, slots=True)
class FP16ComputeFP32ResidualTransform(ModelConfigTransform):
    """Compute in fp16, keep the residual stream in fp32. Needs ``precision.param_dtype="float16"``.

    One block, ``x`` is the residual stream::

        x (fp32) -> attention_norm: fp32 math -> fp16
                 -> projections, attention or GDN, FFN: fp16
                 -> wo / out_proj / w2: fp16 GEMM, returns its fp32 accumulator
        x = x + delta                                           fp32

    The final ``norm`` stays fp32 and a plain ``lm_head`` returns fp32 logits. Norm weights
    keep their fp32 dtype. Pair with ``precision.loss_scale`` (e.g. 256.0-1024.0) in training
    so small gradients do not underflow fp16.
    """

    def transform(self, model):
        # TODO: wire out_dtype=torch.float32 into attention and GDN kernels once
        # upstream varlen_attn and warpdrive GDN support fp32 output without extra overhead.
        found_decoder = False
        for _, decoder_config, _, _ in model.traverse(Decoder.Config):
            found_decoder = True
            decoder_config.residual_dtype = torch.float32
        if not found_decoder:
            raise ValueError(
                "FP16ComputeFP32ResidualTransform requires a Decoder.Config in the model config"
            )

        for fqn, _, _, _ in model.traverse(GroupedLinear.Config):
            raise ValueError(
                f"FP16ComputeFP32ResidualTransform does not support MoE GroupedLinear ({fqn!r}); "
                "GroupedLinear._grouped_mm casts weights to bfloat16."
            )

        converted_projs = 0
        for fqn, linear_config, _, _ in model.traverse(Linear.Config):
            leaf = fqn.rsplit(".", 1)[-1]
            if leaf not in _RESIDUAL_PROJ_NAMES and leaf != "lm_head":
                continue
            if type(linear_config) not in _STOCK_LINEAR_CONFIGS:
                raise ValueError(
                    f"FP16ComputeFP32ResidualTransform cannot set out_dtype on {fqn!r}: "
                    f"{type(linear_config).__qualname__} does not return its fp32 accumulator."
                )
            linear_config.out_dtype = torch.float32
            if leaf in _RESIDUAL_PROJ_NAMES:
                converted_projs += 1
        if converted_projs == 0:
            raise ValueError(
                f"FP16ComputeFP32ResidualTransform found no residual projections "
                f"{sorted(_RESIDUAL_PROJ_NAMES)} in the model config"
            )

        for _, decoder_config, _, _ in model.traverse(Decoder.Config):
            for layer_idx, layer in enumerate(decoder_config.layers):
                for attr in ("attention_norm", "ffn_norm"):
                    norm_config = getattr(layer, attr)
                    if not hasattr(norm_config, "out_dtype"):
                        raise ValueError(
                            f"FP16ComputeFP32ResidualTransform requires layers.{layer_idx}.{attr} "
                            f"to support out_dtype, got {type(norm_config).__qualname__}"
                        )
                    norm_config.out_dtype = torch.float16
                    if (
                        not isinstance(norm_config, RMSNorm.Config)
                        or norm_config.elementwise_affine
                    ):
                        _preserve_param(norm_config, "weight")

            root_norm = decoder_config.norm
            if (
                not isinstance(root_norm, RMSNorm.Config)
                or root_norm.elementwise_affine
            ):
                _preserve_param(root_norm, "weight")

            for _, mod_config, _, _ in decoder_config.traverse(
                Module.Config, recurse=True
            ):
                if isinstance(mod_config, Linear.Config) or not hasattr(
                    mod_config, "out_dtype"
                ):
                    continue
                if (
                    not isinstance(mod_config, RMSNorm.Config)
                    or mod_config.elementwise_affine
                ):
                    _preserve_param(mod_config, "weight")

            for _, gated_norm_config, _, _ in decoder_config.traverse(
                GatedRMSNorm.Config
            ):
                _preserve_param(gated_norm_config, "weight")

        return model
