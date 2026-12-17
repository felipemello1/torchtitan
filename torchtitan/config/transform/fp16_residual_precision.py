# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model transform for fp16 compute with an fp32 residual stream and glue."""

from dataclasses import dataclass

import torch

from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.nn_modules import Conv1d, RMSNorm
from torchtitan.models.common.norm import GatedRMSNorm

from .base import ModelConfigTransform

__all__ = ["FP16ResidualPrecisionTransform"]

_RESIDUAL_PROJ_NAMES = frozenset({"wo", "out_proj", "w2"})
_LAYER_NORM_NAMES = frozenset({"attention_norm", "ffn_norm"})
_GDN_CONV_NAMES = frozenset({"conv_q", "conv_k", "conv_v"})


def _preserve_param(config, param_name: str) -> None:
    if param_name not in config.preserve_dtype_params:
        config.preserve_dtype_params = (*config.preserve_dtype_params, param_name)


@dataclass(kw_only=True, slots=True)
class FP16ResidualPrecisionTransform(ModelConfigTransform):
    """Run fp16 Tensor Core compute while keeping the residual stream and glue in fp32.

    Pair with ``precision.param_dtype="float16"`` (and dynamic loss scaling in training).
    Works identically on A100, H100, B200, and GB300 without changing attention or GDN
    kernels, and backs both trainer and vLLM generator from one model config.

    What changes on a ``Decoder.Config``:
    - ``residual_dtype = torch.float32`` so embeddings promote once at model entry.
    - Residual projections (``wo``, ``out_proj``, ``w2``) and plain ``lm_head`` set
      ``out_dtype = torch.float32`` to return their fp32 GEMM accumulator directly.
    - Layer norms (``attention_norm``, ``ffn_norm``) compute in fp32 and cast output to
      ``torch.float16``; the root ``norm`` stays fp32 for ``lm_head``.
    - Norm weights and (when ``fp32_conv=True``) GDN ``conv_q``/``conv_k``/``conv_v``
      weights are added to ``preserve_dtype_params``.
    """

    fp32_conv: bool = False
    """Preserve GDN short-convolution weights in fp32 so depthwise conv + SiLU runs in fp32.
    Default False keeps fast 16-bit causal_conv1d (~2.6 ms vs ~15 ms across 48 layers on 27B)."""

    def transform(self, model):
        from torchtitan.models.qwen3_5.model import OffsetRMSNorm

        found_decoder = False
        for _, decoder_config, _, _ in model.traverse(Decoder.Config):
            found_decoder = True
            decoder_config.residual_dtype = torch.float32
        if not found_decoder:
            raise ValueError(
                "FP16ResidualPrecisionTransform requires a Decoder.Config in the model config"
            )

        converted_projs = 0
        for fqn, linear_config, _, _ in model.traverse(Linear.Config):
            leaf = fqn.rsplit(".", 1)[-1]
            if leaf in _RESIDUAL_PROJ_NAMES:
                linear_config.out_dtype = torch.float32
                converted_projs += 1
            elif leaf == "lm_head" and not isinstance(
                linear_config, HiMidLoLinear.Config
            ):
                linear_config.out_dtype = torch.float32
        if converted_projs == 0:
            raise ValueError(
                f"FP16ResidualPrecisionTransform found no residual projections "
                f"{sorted(_RESIDUAL_PROJ_NAMES)} in the model config"
            )

        for norm_cls in (RMSNorm.Config, OffsetRMSNorm.Config):
            for fqn, norm_config, _, _ in model.traverse(norm_cls):
                leaf = fqn.rsplit(".", 1)[-1]
                if leaf in _LAYER_NORM_NAMES:
                    norm_config.out_dtype = torch.float16
                if getattr(norm_config, "elementwise_affine", True):
                    _preserve_param(norm_config, "weight")

        for _, gated_norm_config, _, _ in model.traverse(GatedRMSNorm.Config):
            _preserve_param(gated_norm_config, "weight")

        if self.fp32_conv:
            for _, gdn_config, _, _ in model.traverse(GDN.Config):
                for conv_name in _GDN_CONV_NAMES:
                    conv_config = getattr(gdn_config, conv_name, None)
                    if isinstance(conv_config, Conv1d.Config):
                        _preserve_param(conv_config, "weight")

        return model
