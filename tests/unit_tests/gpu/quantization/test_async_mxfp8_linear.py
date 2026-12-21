# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch

import spmd_types as spmd
import torch
import torch.nn as nn
import torch_remat as remat
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    DataParallelMeshDims,
    fully_shard,
    MixedPrecisionPolicy,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.distributed.spmd_types import set_current_spmd_mesh, set_spmd_meshes
from torchtitan.models.common.linear import ColumnParallelLinear, RowParallelLinear
from torchtitan.quantization._fsdp_tensor import _UnshardedFSDPTensor
from torchtitan.quantization.mxfp8 import (
    AsyncMXFP8ColumnParallelLinear,
    AsyncMXFP8RowParallelLinear,
    MXFP8Linear,
    swizzle_mxfp8_scales,
)
from torchtitan.quantization.mxfp8.tensor import _LinearShardedTensorWithMXFP8Compute
from torchtitan.quantization.utils import get_quantized_linear
from torchtitan.tools.utils import has_cuda_capability


class TestSwizzleMXFP8ScalesGPU(unittest.TestCase):
    @unittest.skipUnless(
        torch.cuda.is_available() and has_cuda_capability(10, 0),
        "Requires SM100+ CUDA GPU",
    )
    def test_matches_torchao_triton_rearrange_bitwise(self) -> None:
        if swizzle_mxfp8_scales is None:
            self.skipTest("torchao MXFP8 kernels unavailable")
        from torchao.prototype.mx_formats.kernels import triton_mx_block_rearrange

        for shape in (
            (128, 4),
            (1537, 128),
            (4096, 1280),
            (40960, 64),
            (40960, 128),
            (40960, 256),
        ):
            row_major = torch.randint(
                0, 256, shape, device="cuda", dtype=torch.uint8
            ).view(torch.float8_e8m0fnu)
            for tensor in (row_major, row_major.t().contiguous().t()):
                expected = triton_mx_block_rearrange(tensor)
                actual = swizzle_mxfp8_scales(tensor)
                self.assertTrue(
                    torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
                )


class TestAsyncMXFP8LinearMultiGPU(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 4

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 4
        and has_cuda_capability(10, 0),
        "Requires >= 4 SM100+ CUDA GPUs",
    )
    @with_comms
    def test_dp2_tp2_fsdp2_bias_stacked_and_remat_parity(self) -> None:
        if (
            MXFP8Linear is None
            or AsyncMXFP8ColumnParallelLinear is None
            or AsyncMXFP8RowParallelLinear is None
        ):
            self.skipTest("torchao MXFP8 kernels unavailable")

        from torchtitan.quantization.mxfp8 import async_linear as async_mxfp8_mod

        mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp_shard", "tp"))
        set_spmd_meshes(dense_mesh=mesh, sparse_mesh=None, dense_sp_enabled=True)
        async_mxfp8_mod._SCRATCH_CACHE.clear()
        async_mxfp8_mod._WARNED_SYNC_FALLBACK = False
        try:
            with set_current_spmd_mesh(mesh):
                self._run_dp2_tp2_cases(mesh, async_mxfp8_mod)
        finally:
            async_mxfp8_mod._SCRATCH_CACHE.clear()

    def _run_dp2_tp2_cases(self, mesh, async_mxfp8_mod) -> None:
        dp_group = mesh.get_group("dp_shard")
        tp_group = mesh.get_group("tp")
        tp_rank = tp_group.rank()
        dp_rank = dp_group.rank()

        SyncCol = get_quantized_linear(MXFP8Linear, ColumnParallelLinear)
        SyncRow = get_quantized_linear(MXFP8Linear, RowParallelLinear)
        K, H, N, M_loc = 1024, 2048, 1024, 512

        for bias, num_linears, recompute in (
            (False, 1, False),
            (True, 1, False),
            (True, 2, True),
        ):
            torch.manual_seed(17)
            w0_shape = (num_linears, H, K) if num_linears > 1 else (H, K)
            w0_full = torch.randn(w0_shape, device="cuda", dtype=torch.bfloat16) * 0.1
            w1_full = torch.randn(N, H, device="cuda", dtype=torch.bfloat16) * 0.1
            b0_shape = (num_linears, H) if num_linears > 1 else (H,)
            b0_full = (
                torch.randn(b0_shape, device="cuda", dtype=torch.bfloat16) * 0.05
                if bias
                else None
            )
            b1_full = (
                torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.05
                if bias
                else None
            )

            def build_mlp(col_cls, row_cls):
                col = col_cls.Config(
                    in_features=K,
                    out_features=H,
                    num_linears=num_linears,
                    bias=bias,
                    inplace_wgrad_accum=False,
                ).build()
                row = row_cls.Config(
                    in_features=H,
                    out_features=N,
                    bias=bias,
                    inplace_wgrad_accum=False,
                ).build()
                mlp = nn.Sequential(col, row).to(device="cuda", dtype=torch.bfloat16)
                w0_loc = w0_full.chunk(2, dim=-2)[tp_rank].contiguous()
                w1_loc = w1_full.chunk(2, dim=-1)[tp_rank].contiguous()
                col.weight = nn.Parameter(
                    _LinearShardedTensorWithMXFP8Compute(w0_loc), requires_grad=True
                )
                row.weight = nn.Parameter(
                    _LinearShardedTensorWithMXFP8Compute(w1_loc), requires_grad=True
                )
                spmd.assert_type(
                    col.weight,
                    {dp_group: spmd.R, tp_group: spmd.S(col.weight.ndim - 2)},
                )
                spmd.assert_type(
                    row.weight,
                    {dp_group: spmd.R, tp_group: spmd.S(row.weight.ndim - 1)},
                )
                if bias:
                    assert b0_full is not None and b1_full is not None
                    b0_loc = b0_full.chunk(2, dim=-1)[tp_rank].contiguous()
                    col.bias = nn.Parameter(b0_loc, requires_grad=True)
                    row.bias = nn.Parameter(b1_full.clone(), requires_grad=True)
                    spmd.assert_type(
                        col.bias,
                        {dp_group: spmd.R, tp_group: spmd.S(col.bias.ndim - 1)},
                    )
                    spmd.assert_type(row.bias, {dp_group: spmd.R, tp_group: spmd.I})
                for mod in (col, row):
                    fully_shard(
                        mod,
                        mesh=mesh,
                        dp_mesh_dims=DataParallelMeshDims(shard="dp_shard"),
                        mp_policy=MixedPrecisionPolicy(
                            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
                        ),
                    )
                return mlp

            m_sync = build_mlp(SyncCol, SyncRow)
            m_async = build_mlp(
                AsyncMXFP8ColumnParallelLinear, AsyncMXFP8RowParallelLinear
            )
            seen_unsharded: list[bool] = []
            m_async[0].register_forward_pre_hook(
                lambda mod, _inp: seen_unsharded.append(
                    isinstance(mod.weight, _UnshardedFSDPTensor)
                )
            )

            torch.manual_seed(100 + dp_rank)
            x_full = (
                torch.randn(M_loc * 2, K, device="cuda", dtype=torch.bfloat16) * 0.1
            )
            x_s = x_full[tp_rank * M_loc : (tp_rank + 1) * M_loc].detach().clone()
            x_s.requires_grad_(True)
            x_a = x_s.detach().clone().requires_grad_(True)
            dy = torch.randn(M_loc, N, device="cuda", dtype=torch.bfloat16) * 0.1

            def run_forward(mlp, x):
                h = mlp[0](x)
                if num_linears == 2:
                    h = h[:, 0, :] + h[:, 1, :]
                return mlp[1](h)

            with (
                patch.object(
                    async_mxfp8_mod._AsyncMXFP8ColLinearFunction,
                    "forward",
                    wraps=async_mxfp8_mod._AsyncMXFP8ColLinearFunction.forward,
                ) as col_fwd_spy,
                patch.object(
                    async_mxfp8_mod._AsyncMXFP8RowLinearFunction,
                    "forward",
                    wraps=async_mxfp8_mod._AsyncMXFP8RowLinearFunction.forward,
                ) as row_fwd_spy,
            ):
                if recompute:
                    y_sync = remat.region(run_forward, "sync_blk", recompute=True)(
                        m_sync, x_s
                    )
                    y_async = remat.region(run_forward, "async_blk", recompute=True)(
                        m_async, x_a
                    )
                else:
                    y_sync = run_forward(m_sync, x_s)
                    y_async = run_forward(m_async, x_a)

                y_sync.backward(dy)
                y_async.backward(dy)

            # Prove both async kernels ran (no silent fallback to sync TP).
            self.assertGreater(col_fwd_spy.call_count, 0)
            self.assertGreater(row_fwd_spy.call_count, 0)
            self.assertFalse(async_mxfp8_mod._WARNED_SYNC_FALLBACK)
            self.assertTrue(seen_unsharded and all(seen_unsharded))
            # Async Row splits M into M/R chunks, which can select a different cuBLASLt
            # tile schedule than full-M sync scaled_mm (up to 1 BF16 ULP).
            def local_float(t: torch.Tensor) -> torch.Tensor:
                return (t.to_local() if hasattr(t, "to_local") else t).flatten().float()

            for a, b in (
                (y_sync, y_async),
                (x_s.grad, x_a.grad),
                (m_sync[0].weight.grad, m_async[0].weight.grad),
                (m_sync[1].weight.grad, m_async[1].weight.grad),
            ):
                af, bf = local_float(a), local_float(b)
                cos = torch.nn.functional.cosine_similarity(af, bf, dim=0).item()
                self.assertGreater(cos, 0.9999)
                self.assertTrue(torch.allclose(af, bf, atol=0.1, rtol=2e-2))
            if bias:
                for a, b in (
                    (m_sync[0].bias.grad, m_async[0].bias.grad),
                    (m_sync[1].bias.grad, m_async[1].bias.grad),
                ):
                    af, bf = local_float(a), local_float(b)
                    cos = torch.nn.functional.cosine_similarity(af, bf, dim=0).item()
                    self.assertGreater(cos, 0.9999)
                    self.assertTrue(torch.allclose(af, bf, atol=0.1, rtol=2e-2))


if __name__ == "__main__":
    unittest.main()
