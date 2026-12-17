# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Blackwell (SM100/SM103) adapter for the optional ``invariant_kernel`` package."""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

_SUPPORTED_BLACKWELL_CAPS = ((10, 0), (10, 3))
_invariant_kernel_enabled: bool = False
_run_sm100_spec_into: Any = None
_fixed_matmul: Any = None
_selected_logprobs: Any = None
_causal_conv1d: Any = None
_causal_wy_gdn: Any = None
_swiglu_moe: Any = None


def is_invariant_kernel_enabled() -> bool:
    """Return whether the ``invariant_kernel`` batch-invariant backend is active."""
    return _invariant_kernel_enabled


def enable_invariant_kernel() -> None:
    """Validate Blackwell hardware, apply SM103 compatibility, and cache hot kernels."""
    global _invariant_kernel_enabled, _run_sm100_spec_into, _fixed_matmul, _selected_logprobs
    global _causal_conv1d, _causal_wy_gdn, _swiglu_moe
    if _invariant_kernel_enabled:
        return

    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError(
            "batch_invariant_backend='invariant_kernel' requires NVIDIA CUDA "
            "SM100 (B200) or SM103 (GB300) GPUs."
        )

    capability = torch.cuda.get_device_capability()
    if capability not in _SUPPORTED_BLACKWELL_CAPS:
        raise RuntimeError(
            "batch_invariant_backend='invariant_kernel' requires NVIDIA "
            f"SM100 (B200) or SM103 (GB300), got compute capability {capability}. "
            "Use batch_invariant_backend='batch_invariant_ops' on other GPUs."
        )

    try:
        import invariant_kernel  # noqa: F401  # pyrefly: ignore[missing-import]
    except ImportError as exc:
        raise ImportError(
            "batch_invariant_backend='invariant_kernel' requires the "
            "invariant-kernel package (pip install --no-deps "
            "git+https://github.com/bytedance/Invariant-kernel.git)."
        ) from exc

    if capability == (10, 3):
        _apply_sm103_compat()

    # TODO: Switch to invariant_kernel.ops.bf16_linear once upstream adds a
    # DeepGEMM-free general route so torchtitan calls only public ops.
    from invariant_kernel.kernels.common.linear.fixed_matmul import (  # pyrefly: ignore[missing-import]
        _fixed_matmul as fixed_matmul_fn,
    )
    from invariant_kernel.kernels.common.linear.sm100_core import (  # pyrefly: ignore[missing-import]
        run_sm100_spec_into as run_spec_fn,
    )
    from invariant_kernel.ops.gdn import (  # pyrefly: ignore[missing-import]
        causal_conv1d as causal_conv1d_fn,
        causal_wy_gdn as causal_wy_gdn_fn,
    )
    from invariant_kernel.ops.logprob import (  # pyrefly: ignore[missing-import]
        selected_logprobs as selected_logprobs_fn,
    )
    from invariant_kernel.ops.moe import (  # pyrefly: ignore[missing-import]
        swiglu_moe as swiglu_moe_fn,
    )

    _run_sm100_spec_into = run_spec_fn
    _fixed_matmul = fixed_matmul_fn
    _selected_logprobs = selected_logprobs_fn
    _causal_conv1d = causal_conv1d_fn
    _causal_wy_gdn = causal_wy_gdn_fn
    _swiglu_moe = swiglu_moe_fn
    _invariant_kernel_enabled = True
    logger.info(
        "Activated invariant_kernel batch-invariant backend on SM%d%d",
        capability[0],
        capability[1],
    )


# Shape suffixes: M = rows, K = in_features, N = out_features.


def bf16_mm_invariant_kernel(
    input_MK: torch.Tensor,
    weight_KN: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute batch-invariant BF16 ``input_MK @ weight_KN`` on SM100/SM103.

    Uses the 5-spec Lean/QuACK schedule for ``output_dtype=torch.bfloat16`` and
    ``_fixed_matmul`` for ``torch.float32`` (LM head 248,320 x 2,560 on GB300:
    7-8x faster than ``batch_invariant_ops``'s fp32 matmul at ``M <= 64``,
    1.5-1.7x slower at ``M >= 512``).
    """
    num_rows = int(input_MK.shape[0])
    in_features = int(input_MK.shape[1])
    out_features = int(weight_KN.shape[1])
    if num_rows == 0 or out_features == 0:
        return torch.empty(
            (num_rows, out_features), dtype=output_dtype, device=input_MK.device
        )
    if in_features == 0:
        return torch.zeros(
            (num_rows, out_features), dtype=output_dtype, device=input_MK.device
        )

    input_MK = _ensure_contiguous_aligned(input_MK)
    # F.linear / HiMidLoLinear pass weight_KN = weight.T, so weight_KN.t() is contiguous [N, K].
    weight_NK = _ensure_contiguous_aligned(weight_KN.t())

    if output_dtype == torch.bfloat16:
        spec = _select_bf16_linear_spec(num_rows, out_features, in_features)
        if spec is not None:
            out = torch.empty(
                (num_rows, out_features), dtype=torch.bfloat16, device=input_MK.device
            )
            _run_sm100_spec_into(
                input_MK,
                weight_NK,
                out,
                spec=spec,
                load_deep_gemm_fn=_no_deep_gemm,
            )
            return out

    return _fixed_matmul(input_MK, weight_NK, output_dtype=output_dtype)


def bf16_addmm_invariant_kernel(
    bias: torch.Tensor,
    input_MK: torch.Tensor,
    weight_KN: torch.Tensor,
    *,
    beta: float = 1,
    alpha: float = 1,
) -> torch.Tensor:
    """Compute batch-invariant BF16 ``bias + input_MK @ weight_KN`` on SM100/SM103."""
    if alpha != 1 or beta != 1:
        raise ValueError(
            "invariant_kernel addmm supports only alpha=1 and beta=1, "
            f"got alpha={alpha}, beta={beta}"
        )
    if bias.ndim != 1:
        raise ValueError(
            "invariant_kernel addmm expects 1D bias [N], "
            f"got shape {tuple(bias.shape)}"
        )
    return bf16_mm_invariant_kernel(input_MK, weight_KN) + bias


def selected_logprobs_invariant_kernel(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int,
) -> torch.Tensor:
    """Compute batch-invariant per-token logprobs via ``invariant_kernel.ops.selected_logprobs``.

    ``invariant_kernel`` selects a different kernel variant when logits are not
    16-byte aligned; aligning here keeps trainer and generator on the same one.
    """
    if ignore_index not in (-1, -100):
        raise ValueError(
            f"selected_logprobs_invariant_kernel supports ignore_index in (-1, -100), got {ignore_index}"
        )
    aligned_logits = _ensure_contiguous_aligned(logits)
    logprobs = _selected_logprobs(aligned_logits, labels)
    return torch.where(labels == ignore_index, 0.0, logprobs)


def can_use_invariant_kernel_gdn(
    local_num_k_heads: int,
    local_num_v_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    conv_kernel_size: int,
    *,
    dtype: torch.dtype,
) -> bool:
    """Return whether a rank-local GDN geometry matches ``invariant_kernel`` Causal-WY (C=64)."""
    if dtype != torch.bfloat16:
        return False
    if key_head_dim != 128 or value_head_dim != 128 or conv_kernel_size != 4:
        return False
    if local_num_k_heads <= 0 or local_num_v_heads <= 0:
        return False
    if local_num_v_heads % local_num_k_heads != 0:
        return False
    conv_channels = (2 * local_num_k_heads + local_num_v_heads) * 128
    return conv_channels % 256 == 0


def causal_wy_gdn_train_invariant_kernel(
    mixed_qkv_TC: torch.Tensor,
    conv_weight_CW: torch.Tensor,
    a_TH: torch.Tensor,
    b_TH: torch.Tensor,
    A_log_H: torch.Tensor,
    dt_bias_H: torch.Tensor,
    *,
    local_num_k_heads: int,
    local_num_v_heads: int,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Run ``invariant_kernel`` varlen conv1d + Causal-WY (C=64) GDN training forward/backward."""
    conv_out_TC = _causal_conv1d(
        mixed_qkv_TC,
        conv_weight_CW,
        cu_seqlens=cu_seqlens,
        activation="silu",
    )
    return _causal_wy_gdn(
        conv_out_TC,
        a_TH,
        b_TH,
        A_log_H,
        dt_bias_H,
        Hk=local_num_k_heads,
        Hv=local_num_v_heads,
        cu_seqlens=cu_seqlens,
    )


def swiglu_moe_invariant_kernel(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Call cached ``invariant_kernel.ops.moe.swiglu_moe``."""
    return _swiglu_moe(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
    )


def _apply_sm103_compat() -> None:
    """Adapt upstream ``invariant_kernel`` (targeting SM100) for GB300 (SM103).

    Upstream checks ``sm_capability == (10, 0)`` and passes ``--gpu-arch sm_100a``
    to CuTe DSL, which fails with ``cudaErrorNoKernelImageForDevice`` on SM103:

    1. ``arch.SM100 = (10, 3)`` (``is_sm100`` reads ``SM100`` dynamically).
    2. ``cute_aot_cache._compute_key_digest`` rewrites ``sm_100a -> sm_103a``.
    3. ``cutlass.cute.compile`` rewrites ``sm_100a -> sm_103a`` in ``options``.

    TODO: Delete once upstream ``bytedance/Invariant-kernel`` accepts SM103
    ``(10, 3)`` and selects ``sm_103a`` from the active device capability.
    """
    import cutlass.cute as cute
    import invariant_kernel.kernels.common.arch as arch  # pyrefly: ignore[missing-import]
    import invariant_kernel.kernels.common.cute_aot_cache as aot  # pyrefly: ignore[missing-import]

    arch.SM100 = (10, 3)
    arch._SM100_FAST_CACHE.clear()

    orig_digest = aot._compute_key_digest

    def _sm103_compute_key_digest(**kwargs: Any) -> str:
        if kwargs.get("cuda_arch") == "sm_100a":
            kwargs["cuda_arch"] = "sm_103a"
        compile_options = kwargs.get("compile_options")
        if isinstance(compile_options, str) and "sm_100a" in compile_options:
            kwargs["compile_options"] = compile_options.replace("sm_100a", "sm_103a")
        return orig_digest(**kwargs)

    aot._compute_key_digest = _sm103_compute_key_digest

    orig_cute_compile = cute.compile

    def _sm103_cute_compile(*args: Any, **kwargs: Any) -> Any:
        options = kwargs.get("options")
        if isinstance(options, str) and "sm_100a" in options:
            kwargs["options"] = options.replace("sm_100a", "sm_103a")
        return orig_cute_compile(*args, **kwargs)

    cute.compile = _sm103_cute_compile  # pyrefly: ignore[bad-assignment]


def _ensure_contiguous_aligned(tensor: torch.Tensor) -> torch.Tensor:
    """Return a 2D contiguous, 16-byte-aligned tensor for SM100 tensor-memory loads."""
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() % 16) != 0:
        tensor = tensor.clone()
    return tensor


def _select_bf16_linear_spec(
    num_rows: int, out_features: int, in_features: int
) -> str | None:
    """Pick a 0-ULP SM100 Lean or QuACK linear spec, or ``None`` for Triton fallback.

    All six paths add the ``in_features`` products in the same order in FP32 and
    round once to BF16, so every batch size matches bitwise:

        num_rows <= 8,   out % 64 == 0,  in % 128 == 0   -> L_64x8_s8_t2
        num_rows <= 32,  out % 64 == 0,  in % 128 == 0   -> L_sw_64x32_c11
        num_rows <= 64,  out % 64 == 0,  in % 128 == 0   -> L_64x64_c11_k64
        num_rows > 64,   out % 256 == 0, in % 64 == 0    -> Q_256x256_c21_clc_s6_e2
        num_rows > 64,   out % 64 == 0,  in % 64 == 0    -> Q_256x128_c21_clc_s8e2_wLast
        otherwise                                        -> None (_fixed_matmul)

    Fallback trade-off (e.g. ``out_features=8224`` on Qwen3.5-0.8B/2B): faster than
    ``batch_invariant_ops`` at ``num_rows <= 64``, 2-4x slower at ``num_rows >= 1024``.
    """
    if num_rows <= 64:
        if out_features % 64 != 0 or in_features % 128 != 0:
            return None
        if num_rows <= 8:
            return "L_64x8_s8_t2"
        if num_rows <= 32:
            return "L_sw_64x32_c11"
        return "L_64x64_c11_k64"

    if out_features % 64 != 0 or in_features % 64 != 0:
        return None
    if out_features % 256 == 0:
        return "Q_256x256_c21_clc_s6_e2"
    return "Q_256x128_c21_clc_s8e2_wLast"


def _no_deep_gemm() -> Any:
    raise RuntimeError("DeepGEMM should not be invoked by the Lean/QuACK schedule")
