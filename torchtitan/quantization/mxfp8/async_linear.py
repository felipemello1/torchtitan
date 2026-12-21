# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Async tensor-parallel MXFP8 projections using symmetric-memory DMA."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_remat as remat
from torch.autograd.function import once_differentiable
from torchao.prototype.mx_formats.kernels import mxfp8_quantize_cuda

from torchtitan.distributed.spmd_types import spmd_dense_sp_enabled
from torchtitan.models.common.linear import ColumnParallelLinear, RowParallelLinear
from torchtitan.models.common.linear.async_linear import (
    _tp_group_from_context,
    _warn_once_no_tp_overlap,
    ensure_symm_mem_ops,
)
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    reject_inplace_wgrad_accum,
)

from .._fsdp_tensor import _UnshardedFSDPTensor
from .linear import (
    _MXFP8_SCALING_MODE,
    _resolve_mxfp8_operands,
    MXFP8Linear,
    swizzle_mxfp8_scales,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AsyncMXFP8ColumnParallelLinear",
    "AsyncMXFP8RowParallelLinear",
]

# Shared per-(TP-group, device) symmetric scratch buffer (1 GiB, process lifetime):
# large enough to hold an 81,920-token microbatch's gathered BF16 activation (640 MiB)
# alongside a TP=2 local reduce-scatter staging region (320 MiB) with zero per-layer allocations.
_DEFAULT_SCRATCH_BYTES = 1024 * 1024 * 1024
_SWIZZLE_ROW_TILE = 128
_WARNED_SYNC_FALLBACK = False


def _warn_once_sync_fallback(reason: str) -> None:
    global _WARNED_SYNC_FALLBACK
    if not _WARNED_SYNC_FALLBACK:
        _WARNED_SYNC_FALLBACK = True
        logger.warning(
            "Async MXFP8 projection falling back to synchronous MXFP8 TP (%s).",
            reason,
        )


class _SymmMXFP8Scratch:
    """Shared symmetric-memory buffer and DMA stream for one TP group.

    Example:
        scratch = _get_scratch(tp_group, x.device)
        dst = scratch.view(peer_rank, (local_rows, width), torch.bfloat16, 0)
    """

    def __init__(self, group_name: str, device: torch.device) -> None:
        symm_mem = ensure_symm_mem_ops()
        self.buf = symm_mem.empty(
            _DEFAULT_SCRATCH_BYTES, dtype=torch.uint8, device=device
        )
        self.hdl = symm_mem.rendezvous(self.buf, group_name)
        self.comm_stream = torch.cuda.Stream(device=device)

    def view(
        self,
        peer: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        byte_offset: int = 0,
    ) -> torch.Tensor:
        """Return a typed view into ``peer``'s symmetric buffer at ``byte_offset``.

        Example:
            scratch.view(peer=1, shape=(512, 4096), dtype=torch.bfloat16, byte_offset=0)
        """
        elem_size = torch.empty((), dtype=dtype).element_size()
        return self.hdl.get_buffer(
            peer, shape, dtype, storage_offset=byte_offset // elem_size
        )


_SCRATCH_CACHE: dict[tuple[str, int], _SymmMXFP8Scratch] = {}


def _get_scratch(group: dist.ProcessGroup, device: torch.device) -> _SymmMXFP8Scratch:
    key = (group.group_name, device.index)
    scratch = _SCRATCH_CACHE.get(key)
    if scratch is None:
        scratch = _SymmMXFP8Scratch(group.group_name, device)
        _SCRATCH_CACHE[key] = scratch
    return scratch


def _scaled_mm_mxfp8(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return F.scaled_mm(
        a_q,
        b_q,
        scale_a=scale_a,
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_b=scale_b,
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        bias=bias,
        output_dtype=output_dtype,
    )


def _check_bf16_operands(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> None:
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError(
            "AsyncMXFP8 linear requires BF16 activations and weights; "
            f"got activation dtype {x.dtype} and weight dtype {weight.dtype}."
        )
    if bias is not None and bias.dtype != torch.bfloat16:
        raise ValueError(
            f"AsyncMXFP8 linear requires a BF16 bias; got bias dtype {bias.dtype}."
        )


class _AsyncMXFP8RowLinearFunction(torch.autograd.Function):
    """Overlap MXFP8 row-parallel GEMM with symmetric-memory DMA collectives.

    Example (TP = R ranks, sequence-major M tokens):
        forward : compute peer [M / R, N] slices -> DMA copy while computing local slice
        backward: DMA all-gather dy [M / R, N] -> [M, N] overlapped with x_col quantize
    """

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor,
        *,
        x_shard_k: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        group: dist.ProcessGroup,
    ) -> None:
        spmd.assert_type(x_shard_k, {group: spmd.S(1)})
        spmd.assert_type(weight, {group: spmd.S(weight.ndim - 1)})
        if bias is not None:
            spmd.assert_type(bias, {group: spmd.I})
        spmd.assert_local_type_like(
            result,
            x_shard_k,
            {group: spmd.S(0)},  # pyrefly: ignore [bad-argument-type]
        )

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_shard_k: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        _check_bf16_operands(x_shard_k, weight, bias)
        operands = _resolve_mxfp8_operands(weight)
        input_shape = x_shard_k.shape
        x_2d = x_shard_k.reshape(-1, input_shape[-1]).contiguous()
        total_rows = x_2d.shape[0]
        world_size = group.size()
        rank = group.rank()
        local_rows = total_rows // world_size
        out_features = math.prod(weight.shape[:-1])
        scratch = _get_scratch(group, x_2d.device)
        comp_stream = torch.cuda.current_stream(x_2d.device)
        comm_stream = scratch.comm_stream
        slot_bytes = local_rows * out_features * x_2d.element_size()

        comm_stream.wait_stream(comp_stream)
        with torch.cuda.stream(comm_stream):
            scratch.hdl.barrier(channel=0)

        keep_alive: list[torch.Tensor] = []
        for step in range(1, world_size):
            dst = (rank + step) % world_size
            x_dst = x_2d[dst * local_rows : (dst + 1) * local_rows]
            xq_p, _, xs_p, _ = mxfp8_quantize_cuda(
                x_dst, rowwise=True, colwise=False, scaling_mode=_MXFP8_SCALING_MODE
            )
            xs_p = swizzle_mxfp8_scales(xs_p)
            y_peer = _scaled_mm_mxfp8(
                xq_p,
                operands.weight_qdata_fprop_KN,
                xs_p,
                operands.weight_scale_fprop_swizzled,
                torch.bfloat16,
            )
            ev = torch.cuda.Event()
            ev.record(comp_stream)
            keep_alive.append(y_peer)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev)
                dst_slot = scratch.view(
                    dst,
                    (local_rows, out_features),
                    torch.bfloat16,
                    (step - 1) * slot_bytes,
                )
                dst_slot.copy_(y_peer, non_blocking=True)

        with torch.cuda.stream(comm_stream):
            scratch.hdl.barrier(channel=1)

        x_mine = x_2d[rank * local_rows : (rank + 1) * local_rows]
        xq_m, _, xs_m, _ = mxfp8_quantize_cuda(
            x_mine, rowwise=True, colwise=False, scaling_mode=_MXFP8_SCALING_MODE
        )
        xs_m = swizzle_mxfp8_scales(xs_m)
        y_m = _scaled_mm_mxfp8(
            xq_m,
            operands.weight_qdata_fprop_KN,
            xs_m,
            operands.weight_scale_fprop_swizzled,
            torch.bfloat16,
        )

        comp_stream.wait_stream(comm_stream)
        for step in range(1, world_size):
            recv_slot = scratch.view(
                rank,
                (local_rows, out_features),
                torch.bfloat16,
                (step - 1) * slot_bytes,
            )
            y_m = y_m + recv_slot
        if bias is not None:
            y_m = y_m + bias.flatten()

        has_unsharded = isinstance(weight, _UnshardedFSDPTensor)
        if has_unsharded:
            ctx.save_for_backward(x_shard_k, weight)
        else:
            ctx.save_for_backward(
                x_shard_k,
                operands.weight_qdata_dgrad_NK,
                operands.weight_scale_dgrad_swizzled,
            )
        ctx.has_unsharded = has_unsharded
        ctx.input_shape = input_shape
        ctx.weight_shape = weight.shape
        ctx.wgrad_dtype = weight.grad_dtype or weight.dtype
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.group = group

        out_leading = list(input_shape[:-1])
        out_leading[0] = out_leading[0] // world_size
        return y_m.reshape(*out_leading, out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):  # pyrefly: ignore[bad-override]
        if ctx.has_unsharded:
            x_shard_k, weight = ctx.saved_tensors
            if not isinstance(weight, _UnshardedFSDPTensor):
                raise RuntimeError(
                    "FSDP restored an incompatible MXFP8 weight of type "
                    f"{type(weight).__qualname__}"
                )
            operands = weight.operands
            w_dgrad_q = operands.weight_qdata_dgrad_NK
            w_dgrad_s = operands.weight_scale_dgrad_swizzled
        else:
            x_shard_k, w_dgrad_q, w_dgrad_s = ctx.saved_tensors

        group = ctx.group
        world_size = group.size()
        rank = group.rank()
        dy_m = grad_output.contiguous().reshape(-1, grad_output.shape[-1])
        local_rows, out_features = dy_m.shape
        total_rows = local_rows * world_size
        scratch = _get_scratch(group, dy_m.device)
        comp_stream = torch.cuda.current_stream(dy_m.device)
        comm_stream = scratch.comm_stream

        comm_stream.wait_stream(comp_stream)
        with torch.cuda.stream(comm_stream):
            scratch.hdl.barrier(channel=2)
            for peer in range(world_size):
                full_dst = scratch.view(
                    peer, (total_rows, out_features), torch.bfloat16, 0
                )
                full_dst[rank * local_rows : (rank + 1) * local_rows].copy_(
                    dy_m, non_blocking=True
                )
            scratch.hdl.barrier(channel=3)

        x_cq = x_cs = None
        if ctx.needs_input_grad[1]:
            x_2d = x_shard_k.reshape(-1, ctx.input_shape[-1]).contiguous()
            _, x_cq, _, x_cs = mxfp8_quantize_cuda(
                x_2d, rowwise=False, colwise=True, scaling_mode=_MXFP8_SCALING_MODE
            )
            x_cs = swizzle_mxfp8_scales(x_cs)

        comp_stream.wait_stream(comm_stream)
        dy_full = scratch.view(rank, (total_rows, out_features), torch.bfloat16, 0)

        grad_input = grad_weight = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dy_rq, dy_cq, dy_rs, dy_cs = mxfp8_quantize_cuda(
                dy_full,
                rowwise=ctx.needs_input_grad[0],
                colwise=ctx.needs_input_grad[1],
                scaling_mode=_MXFP8_SCALING_MODE,
            )
            if ctx.needs_input_grad[0]:
                dy_rs = swizzle_mxfp8_scales(dy_rs)
                dx_2d = _scaled_mm_mxfp8(
                    dy_rq, w_dgrad_q, dy_rs, w_dgrad_s, torch.bfloat16
                )
                grad_input = dx_2d.reshape(ctx.input_shape)
            if ctx.needs_input_grad[1]:
                assert x_cq is not None and x_cs is not None
                dy_cs = swizzle_mxfp8_scales(dy_cs)
                dw_2d = _scaled_mm_mxfp8(dy_cq.t(), x_cq, dy_cs, x_cs, ctx.wgrad_dtype)
                grad_weight = dw_2d.view(ctx.weight_shape)

        # dy_full is already gathered across TP, so bias grad needs no extra collective.
        grad_bias = (
            dy_full.sum(dim=0).view(ctx.bias_shape)
            if ctx.bias_shape is not None
            else None
        )
        return grad_input, grad_weight, grad_bias, None


class _AsyncMXFP8ColLinearFunction(torch.autograd.Function):
    """MXFP8 column-parallel projection with FP8 gather and overlapped backward comms.

    Example (TP = R ranks, sequence-major M tokens):
        forward : quantize local [M / R, K] -> sync FP8 DMA all-gather (1.03 bytes/elem vs 2 BF16) -> GEMM
        backward: DMA all-gather x_m overlapped with dgrad; DMA reduce-scatter dx overlapped with wgrad
    """

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor,
        *,
        x_shard_m: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        group: dist.ProcessGroup,
    ) -> None:
        spmd.assert_type(x_shard_m, {group: spmd.S(0)})
        spmd.assert_type(weight, {group: spmd.S(weight.ndim - 2)})
        if bias is not None:
            spmd.assert_type(bias, {group: spmd.S(bias.ndim - 1)})
        spmd.assert_local_type_like(
            result,
            x_shard_m,
            {group: spmd.S(1)},  # pyrefly: ignore [bad-argument-type]
        )

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_shard_m: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        _check_bf16_operands(x_shard_m, weight, bias)
        operands = _resolve_mxfp8_operands(weight)
        input_shape = x_shard_m.shape
        x_m = x_shard_m.reshape(-1, input_shape[-1]).contiguous()
        local_rows, in_features = x_m.shape
        world_size = group.size()
        rank = group.rank()
        total_rows = local_rows * world_size
        local_out_features = math.prod(weight.shape[:-1])
        scratch = _get_scratch(group, x_m.device)

        xq_l, _, xs_l, _ = mxfp8_quantize_cuda(
            x_m, rowwise=True, colwise=False, scaling_mode=_MXFP8_SCALING_MODE
        )
        xs_l_sw = swizzle_mxfp8_scales(xs_l)
        sc_rows, sc_cols = xs_l_sw.shape
        q_bytes = total_rows * in_features

        # Synchronous FP8 gather on compute stream: each rank quantizes only 1/R of the
        # rows and copies 1.03 bytes/elem (FP8 + E8M0 scale) instead of 2 bytes BF16.
        scratch.hdl.barrier(channel=0)
        for peer in range(world_size):
            dst_q = scratch.view(
                peer, (total_rows, in_features), torch.float8_e4m3fn, 0
            )
            dst_s = scratch.view(
                peer, (world_size * sc_rows, sc_cols), torch.uint8, q_bytes
            )
            dst_q[rank * local_rows : (rank + 1) * local_rows].copy_(xq_l)
            dst_s[rank * sc_rows : (rank + 1) * sc_rows].copy_(
                xs_l_sw.view(torch.uint8)
            )
        scratch.hdl.barrier(channel=1)

        my_q = scratch.view(rank, (total_rows, in_features), torch.float8_e4m3fn, 0)
        my_s = scratch.view(
            rank, (world_size * sc_rows, sc_cols), torch.uint8, q_bytes
        ).view(torch.float8_e8m0fnu)
        y_2d = _scaled_mm_mxfp8(
            my_q,
            operands.weight_qdata_fprop_KN,
            my_s,
            operands.weight_scale_fprop_swizzled,
            torch.bfloat16,
            bias=None if bias is None else bias.flatten(),
        )

        has_unsharded = isinstance(weight, _UnshardedFSDPTensor)
        if has_unsharded:
            ctx.save_for_backward(x_shard_m, weight)
        else:
            ctx.save_for_backward(
                x_shard_m,
                operands.weight_qdata_dgrad_NK,
                operands.weight_scale_dgrad_swizzled,
            )
        ctx.has_unsharded = has_unsharded
        ctx.input_shape = input_shape
        ctx.weight_shape = weight.shape
        ctx.wgrad_dtype = weight.grad_dtype or weight.dtype
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.group = group

        out_leading = list(input_shape[:-1])
        out_leading[0] = out_leading[0] * world_size
        return y_2d.reshape(*out_leading, local_out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):  # pyrefly: ignore[bad-override]
        if ctx.has_unsharded:
            x_shard_m, weight = ctx.saved_tensors
            if not isinstance(weight, _UnshardedFSDPTensor):
                raise RuntimeError(
                    "FSDP restored an incompatible MXFP8 weight of type "
                    f"{type(weight).__qualname__}"
                )
            operands = weight.operands
            w_dgrad_q = operands.weight_qdata_dgrad_NK
            w_dgrad_s = operands.weight_scale_dgrad_swizzled
        else:
            x_shard_m, w_dgrad_q, w_dgrad_s = ctx.saved_tensors

        group = ctx.group
        world_size = group.size()
        rank = group.rank()
        x_m = x_shard_m.reshape(-1, ctx.input_shape[-1]).contiguous()
        local_rows, in_features = x_m.shape
        total_rows = local_rows * world_size
        dy_n = grad_output.contiguous().reshape(-1, grad_output.shape[-1])
        scratch = _get_scratch(group, dy_n.device)
        comp_stream = torch.cuda.current_stream(dy_n.device)
        comm_stream = scratch.comm_stream

        needs_dgrad = ctx.needs_input_grad[0]
        needs_wgrad = ctx.needs_input_grad[1]
        if needs_wgrad:
            comm_stream.wait_stream(comp_stream)
            with torch.cuda.stream(comm_stream):
                scratch.hdl.barrier(channel=2)
                for peer in range(world_size):
                    full_dst = scratch.view(
                        peer, (total_rows, in_features), torch.bfloat16, 0
                    )
                    full_dst[rank * local_rows : (rank + 1) * local_rows].copy_(
                        x_m, non_blocking=True
                    )
                scratch.hdl.barrier(channel=3)

        dy_rq = dy_cq = dy_rs = dy_cs = None
        if needs_dgrad or needs_wgrad:
            dy_rq, dy_cq, dy_rs, dy_cs = mxfp8_quantize_cuda(
                dy_n,
                rowwise=needs_dgrad,
                colwise=needs_wgrad,
                scaling_mode=_MXFP8_SCALING_MODE,
            )

        dx_full = None
        if needs_dgrad:
            assert dy_rq is not None and dy_rs is not None
            dy_rs = swizzle_mxfp8_scales(dy_rs)
            dx_full = _scaled_mm_mxfp8(
                dy_rq, w_dgrad_q, dy_rs, w_dgrad_s, torch.bfloat16
            )

        x_full = None
        if needs_wgrad:
            comp_stream.wait_stream(comm_stream)
            x_full = scratch.view(rank, (total_rows, in_features), torch.bfloat16, 0)

        elem_bytes = x_m.element_size()
        dx_base_off = total_rows * in_features * elem_bytes
        slot_bytes = local_rows * in_features * elem_bytes
        if needs_dgrad:
            assert dx_full is not None
            comm_stream.wait_stream(comp_stream)
            with torch.cuda.stream(comm_stream):
                scratch.hdl.barrier(channel=4)
                for step in range(1, world_size):
                    dst = (rank + step) % world_size
                    dst_slot = scratch.view(
                        dst,
                        (local_rows, in_features),
                        torch.bfloat16,
                        dx_base_off + (step - 1) * slot_bytes,
                    )
                    dst_slot.copy_(
                        dx_full[dst * local_rows : (dst + 1) * local_rows],
                        non_blocking=True,
                    )
                scratch.hdl.barrier(channel=5)

        grad_weight = None
        if needs_wgrad:
            assert x_full is not None and dy_cq is not None and dy_cs is not None
            _, x_cq, _, x_cs = mxfp8_quantize_cuda(
                x_full, rowwise=False, colwise=True, scaling_mode=_MXFP8_SCALING_MODE
            )
            x_cs = swizzle_mxfp8_scales(x_cs)
            dy_cs = swizzle_mxfp8_scales(dy_cs)
            dw_2d = _scaled_mm_mxfp8(dy_cq.t(), x_cq, dy_cs, x_cs, ctx.wgrad_dtype)
            grad_weight = dw_2d.view(ctx.weight_shape)

        grad_input = None
        if needs_dgrad:
            assert dx_full is not None
            comp_stream.wait_stream(comm_stream)
            dx_m = dx_full[rank * local_rows : (rank + 1) * local_rows]
            for step in range(1, world_size):
                recv_slot = scratch.view(
                    rank,
                    (local_rows, in_features),
                    torch.bfloat16,
                    dx_base_off + (step - 1) * slot_bytes,
                )
                dx_m = dx_m + recv_slot
            grad_input = dx_m.reshape(ctx.input_shape)

        grad_bias = (
            dy_n.sum(dim=0).view(ctx.bias_shape) if ctx.bias_shape is not None else None
        )
        return grad_input, grad_weight, grad_bias, None


def _reject_mxfp8_saved_activation(config: MXFP8Linear.Config, cls_name: str) -> None:
    if config.input_activation_format_for_backward != "bf16":
        raise ValueError(
            f"{cls_name} requires input_activation_format_for_backward='bf16'; "
            f"got {config.input_activation_format_for_backward!r}."
        )


class AsyncMXFP8RowParallelLinear(MXFP8Linear, RowParallelLinear):
    """Overlap MXFP8 row-parallel projection with symmetric-memory DMA reduce-scatter.

    Example:
        x_shard_k [M, K / R] -> AsyncMXFP8RowParallelLinear -> y_shard_m [M / R, N]
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MXFP8Linear.Config, RowParallelLinear.Config):
        inplace_wgrad_accum: bool = False

        def __post_init__(self) -> None:
            MXFP8Linear.Config.__post_init__(self)
            _reject_mxfp8_saved_activation(self, "AsyncMXFP8RowParallelLinear")
            reject_inplace_wgrad_accum(
                self, "AsyncMXFP8RowParallelLinear computes its own WGRAD"
            )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if type(self)._linear is not AsyncMXFP8RowParallelLinear._linear:
            raise RuntimeError(
                "AsyncMXFP8RowParallelLinear does not support converted linear modules"
            )
        tp_group = _tp_group_from_context()
        if tp_group is None:
            _warn_once_no_tp_overlap()
            return RowParallelLinear.forward(self, input)
        if not spmd_dense_sp_enabled():
            return RowParallelLinear.forward(self, input)

        total_rows = math.prod(input.shape[:-1])
        world_size = tp_group.size()
        out_features = self.num_linears * self.out_features
        bytes_needed = total_rows * out_features * input.element_size()
        if (
            input.shape[0] % world_size != 0
            or total_rows % (_SWIZZLE_ROW_TILE * world_size) != 0
            or bytes_needed > _DEFAULT_SCRATCH_BYTES
        ):
            _warn_once_sync_fallback(
                f"shape={tuple(input.shape)}, bytes={bytes_needed}, "
                f"scratch={_DEFAULT_SCRATCH_BYTES}"
            )
            return RowParallelLinear.forward(self, input)

        weight, bias = self.weight, self.bias
        output = remat.region(
            _AsyncMXFP8RowLinearFunction.apply,
            self.remat_region_name("linear"),
            recompute=self.remat_should_recompute("linear"),
        )(input, weight, bias, tp_group)
        return self._unflatten_output(output, weight)


class AsyncMXFP8ColumnParallelLinear(MXFP8Linear, ColumnParallelLinear):
    """MXFP8 column-parallel projection with FP8 DMA gather and overlapped backward.

    Example:
        x_shard_m [M / R, K] -> AsyncMXFP8ColumnParallelLinear -> y_shard_n [M, N / R]
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MXFP8Linear.Config, ColumnParallelLinear.Config):
        inplace_wgrad_accum: bool = False

        def __post_init__(self) -> None:
            MXFP8Linear.Config.__post_init__(self)
            _reject_mxfp8_saved_activation(self, "AsyncMXFP8ColumnParallelLinear")
            reject_inplace_wgrad_accum(
                self, "AsyncMXFP8ColumnParallelLinear computes its own WGRAD"
            )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if type(self)._linear is not AsyncMXFP8ColumnParallelLinear._linear:
            raise RuntimeError(
                "AsyncMXFP8ColumnParallelLinear does not support converted linear modules"
            )
        tp_group = _tp_group_from_context()
        if tp_group is None:
            _warn_once_no_tp_overlap()
            return ColumnParallelLinear.forward(self, input)
        if not spmd_dense_sp_enabled():
            return ColumnParallelLinear.forward(self, input)

        local_rows = math.prod(input.shape[:-1])
        world_size = tp_group.size()
        in_features = input.shape[-1]
        bytes_needed = (
            local_rows * world_size * in_features * input.element_size()
            + (world_size - 1) * local_rows * in_features * input.element_size()
        )
        if local_rows % _SWIZZLE_ROW_TILE != 0 or bytes_needed > _DEFAULT_SCRATCH_BYTES:
            _warn_once_sync_fallback(
                f"shape={tuple(input.shape)}, bytes={bytes_needed}, "
                f"scratch={_DEFAULT_SCRATCH_BYTES}"
            )
            return ColumnParallelLinear.forward(self, input)

        weight, bias = self.weight, self.bias
        output = remat.region(
            _AsyncMXFP8ColLinearFunction.apply,
            self.remat_region_name("linear"),
            recompute=self.remat_should_recompute("linear"),
        )(input, weight, bias, tp_group)
        return self._unflatten_output(output, weight)
