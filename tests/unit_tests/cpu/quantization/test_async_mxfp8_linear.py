# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.quantization.mxfp8 import (
    AsyncMXFP8ColumnParallelLinear,
    AsyncMXFP8RowParallelLinear,
    swizzle_mxfp8_scales,
)


def _reference_swizzle_32_4_4(scale_tensor: torch.Tensor) -> torch.Tensor:
    """Reference tcgen05 SWIZZLE_32_4_4 layout matching NVIDIA cuBLAS docs."""
    rows, cols = scale_tensor.shape
    padded_rows = ((rows + 127) // 128) * 128
    padded_cols = ((cols + 3) // 4) * 4
    u8 = scale_tensor.view(torch.uint8)
    if padded_rows != rows or padded_cols != cols:
        u8 = torch.nn.functional.pad(u8, (0, padded_cols - cols, 0, padded_rows - rows))
    return (
        u8.reshape(padded_rows // 128, 4, 32, padded_cols // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(padded_rows, padded_cols)
        .view(scale_tensor.dtype)
    )


class TestSwizzleMXFP8Scales(unittest.TestCase):
    def setUp(self) -> None:
        if swizzle_mxfp8_scales is None:
            self.skipTest("torchao MXFP8 kernels unavailable")

    def test_matches_reference_for_row_major_col_major_and_padded(self) -> None:
        assert swizzle_mxfp8_scales is not None
        for shape in ((128, 4), (256, 64), (512, 128), (137, 13), (300, 128)):
            row_major = torch.randint(0, 256, shape, dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            )
            ref = _reference_swizzle_32_4_4(row_major)
            self.assertTrue(
                torch.equal(
                    swizzle_mxfp8_scales(row_major).view(torch.uint8),
                    ref.view(torch.uint8),
                )
            )

            col_major = row_major.t().contiguous().t()
            self.assertTrue(
                torch.equal(
                    swizzle_mxfp8_scales(col_major).view(torch.uint8),
                    ref.view(torch.uint8),
                )
            )

    def test_matches_reference_for_strided_input(self) -> None:
        assert swizzle_mxfp8_scales is not None
        wide = torch.randint(0, 256, (256, 128), dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        # Column-strided, row-strided, unaligned slice, and contiguous unaligned
        # storage-offset views must all match the reference cleanly.
        unaligned_contig = (
            torch.randint(0, 256, (520,), dtype=torch.uint8)[3:515]
            .view(128, 4)
            .view(torch.float8_e8m0fnu)
        )
        for view in (wide[:, ::2], wide[::2], wide[:, 1:9], unaligned_contig):
            ref = _reference_swizzle_32_4_4(view)
            self.assertTrue(
                torch.equal(
                    swizzle_mxfp8_scales(view).view(torch.uint8),
                    ref.view(torch.uint8),
                )
            )


class TestAsyncMXFP8ConfigValidation(unittest.TestCase):
    def setUp(self) -> None:
        if AsyncMXFP8RowParallelLinear is None:
            self.skipTest("torchao MXFP8 kernels unavailable")

    def test_rejects_inplace_wgrad_accum_and_mxfp8_saved_activation(self) -> None:
        assert AsyncMXFP8RowParallelLinear is not None
        assert AsyncMXFP8ColumnParallelLinear is not None
        for cls in (AsyncMXFP8RowParallelLinear, AsyncMXFP8ColumnParallelLinear):
            with self.assertRaisesRegex(ValueError, "inplace_wgrad_accum"):
                cls.Config(in_features=128, out_features=128, inplace_wgrad_accum=True)
            with self.assertRaisesRegex(
                ValueError, "input_activation_format_for_backward='bf16'"
            ):
                cls.Config(
                    in_features=128,
                    out_features=128,
                    input_activation_format_for_backward="mxfp8",
                )


if __name__ == "__main__":
    unittest.main()
