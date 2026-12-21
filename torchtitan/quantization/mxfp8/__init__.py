# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 quantization building blocks."""

_mxfp8_linear_import_error: ImportError | None = None
_async_mxfp8_linear_import_error: ImportError | None = None

try:
    # The 32x32 swizzled cast kernels are newer than released torchao builds.
    # Keep the package importable for other quantization modes and defer the
    # actionable error to MXFP8LinearTransform.transform.
    from .linear import MXFP8Linear, swizzle_mxfp8_scales
except ImportError as import_error:
    MXFP8Linear = None
    swizzle_mxfp8_scales = None
    _mxfp8_linear_import_error = import_error

if MXFP8Linear is not None:
    try:
        from .async_linear import (
            AsyncMXFP8ColumnParallelLinear,
            AsyncMXFP8RowParallelLinear,
        )
    except ImportError as import_error:
        AsyncMXFP8ColumnParallelLinear = None
        AsyncMXFP8RowParallelLinear = None
        _async_mxfp8_linear_import_error = import_error
else:
    AsyncMXFP8ColumnParallelLinear = None
    AsyncMXFP8RowParallelLinear = None


__all__ = [
    "AsyncMXFP8ColumnParallelLinear",
    "AsyncMXFP8RowParallelLinear",
    "MXFP8Linear",
    "swizzle_mxfp8_scales",
]
