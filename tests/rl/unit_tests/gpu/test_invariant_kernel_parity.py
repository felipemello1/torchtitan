# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Blackwell (SM100/SM103) GPU parity tests for the ``invariant_kernel`` backend."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import unittest
from unittest import mock

import torch
import torchtitan.distributed.invariant_kernel as ik_mod
from torchtitan.config import DebugConfig
from torchtitan.distributed.batch_invariant import set_batch_invariance
from torchtitan.distributed.invariant_kernel import is_invariant_kernel_enabled
from torchtitan_recipes.rl.alphabet_sort import (
    rl_grpo_qwen3_0_6b_varlen_batch_invariant,
)
from torchtitan_recipes.tests.rl.alphabet_sort import (
    rl_grpo_qwen3_moe_debug_varlen_batch_invariant,
)

import tests.rl.unit_tests.gpu.test_bitwise_parity as bitwise_parity

_HAS_BLACKWELL = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
)


def _with_invariant_kernel_backend(config):
    debug = DebugConfig(
        batch_invariant=True,
        deterministic=True,
        batch_invariant_backend="invariant_kernel",
    )
    return dataclasses.replace(
        config,
        trainer=dataclasses.replace(config.trainer, debug=debug),
        generator=dataclasses.replace(config.generator, debug=debug),
    )


def _qwen3_1gpu_ik_config(base_config_fn, flavor: str):
    from torchtitan.models.qwen3 import build_model_config
    from torchtitan_recipes.rl.model_configs import build_rl_model_configs

    config = _with_invariant_kernel_backend(base_config_fn(seq_len=1024))
    trainer_p = dataclasses.replace(
        config.trainer.parallelism,
        data_parallel_shard_degree=1,
        tensor_parallel_degree=1,
        expert_parallel_degree=1,
    )
    gen_p = dataclasses.replace(
        config.generator.parallelism,
        data_parallel_degree=1,
        tensor_parallel_degree=1,
        expert_parallel_degree=1,
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        flavor,
        seq_len=1024,
        attn_backend="varlen",
        trainer_parallelism=trainer_p,
        generator_parallelism=gen_p,
    )
    for model_config in (trainer_model, generator_model):
        model_config.local_compile.regions = []
    return dataclasses.replace(
        config,
        trainer=dataclasses.replace(
            config.trainer, model=trainer_model, parallelism=trainer_p
        ),
        generator=dataclasses.replace(
            config.generator, model=generator_model, parallelism=gen_p
        ),
    )


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestInvariantKernelLinear(unittest.TestCase):
    """Verify 0-ULP BF16 linear invariance, non-BF16 fallback, and cuBLAS backward dispatch."""

    @classmethod
    def setUpClass(cls):
        set_batch_invariance(True, backend="invariant_kernel")
        assert is_invariant_kernel_enabled()

    def test_bf16_mm_and_addmm_0ulp_across_cutoffs_and_model_shapes(self):
        """Solo M=1 matches every schedule cutoff and model projection shape bit for bit."""
        shapes = [
            (6144, 1024),  # Qwen3-0.6B FFN
            (19456, 2560),  # Qwen3-4B FFN
            (8224, 1024),  # Qwen3.5-0.8B GDN in_proj (N % 64 == 32 -> _fixed_matmul)
            (12352, 2560),  # Qwen3.5-4B GDN in_proj (N % 64 == 0, N % 256 != 0)
            (8192, 2048),  # Qwen3.5-35B / Qwen4-35B attention / GDN
            (128, 192),  # K % 128 == 64 -> _fixed_matmul at M<=64, QuACK at M>64
            (1, 2048),  # Shared expert scalar gate (N == 1)
            (32, 2048),  # GDN a/b projection (N == 32)
        ]
        m_values = (1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 1024)

        torch.manual_seed(0)
        with (
            mock.patch.object(
                ik_mod, "_run_sm100_spec_into", wraps=ik_mod._run_sm100_spec_into
            ) as spec_spy,
            mock.patch.object(
                ik_mod, "_fixed_matmul", wraps=ik_mod._fixed_matmul
            ) as triton_spy,
        ):
            for n, k in shapes:
                x_full = torch.randn(
                    max(m_values), k, device="cuda", dtype=torch.bfloat16
                )
                weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
                bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

                ref_mm = torch.nn.functional.linear(x_full[:1], weight)
                ref_addmm = torch.nn.functional.linear(x_full[:1], weight, bias)
                for m in m_values:
                    out_mm = torch.nn.functional.linear(x_full[:m], weight)
                    out_addmm = torch.nn.functional.linear(x_full[:m], weight, bias)
                    self.assertTrue(
                        torch.equal(ref_mm, out_mm[:1]),
                        f"mm mismatch for shape (N={n}, K={k}) at M={m}",
                    )
                    self.assertTrue(
                        torch.equal(ref_addmm, out_addmm[:1]),
                        f"addmm mismatch for shape (N={n}, K={k}) at M={m}",
                    )
            self.assertGreater(spec_spy.call_count, 0)
            self.assertGreater(triton_spy.call_count, 0)

    def test_empty_unaligned_fp32_addmm_and_backward(self):
        """Truly unaligned slices, empty dims, FP32 biased addmm, and BF16 backward all succeed."""
        torch.manual_seed(1)
        # Offset by 1 bf16 element (2 bytes) so data_ptr() % 16 != 0.
        buf = torch.randn(1 + 65 * 256, device="cuda", dtype=torch.bfloat16)
        x_unaligned = buf[1:].view(65, 256).detach().requires_grad_(True)
        self.assertNotEqual(x_unaligned.data_ptr() % 16, 0)
        weight = torch.randn(
            128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        bias = torch.randn(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        y = torch.nn.functional.linear(x_unaligned, weight, bias)
        y.float().square().mean().backward()
        self.assertIsNotNone(x_unaligned.grad)
        self.assertIsNotNone(weight.grad)
        self.assertIsNotNone(bias.grad)
        self.assertTrue(torch.isfinite(x_unaligned.grad).all())
        self.assertTrue(torch.isfinite(weight.grad).all())

        # Empty M == 0
        empty_x = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
        empty_y = torch.nn.functional.linear(empty_x, weight.detach())
        self.assertEqual(tuple(empty_y.shape), (0, 128))

        # Non-BF16 addmm (e.g. FP32 linear with bias) falls back cleanly to batch_invariant_ops.
        x_f32 = torch.randn(
            16, 64, device="cuda", dtype=torch.float32, requires_grad=True
        )
        w_f32 = torch.randn(
            32, 64, device="cuda", dtype=torch.float32, requires_grad=True
        )
        b_f32 = torch.randn(32, device="cuda", dtype=torch.float32, requires_grad=True)
        y_f32 = torch.nn.functional.linear(x_f32, w_f32, b_f32)
        y_f32.square().mean().backward()
        self.assertTrue(torch.isfinite(y_f32).all())
        self.assertTrue(torch.isfinite(x_f32.grad).all())
        self.assertTrue(torch.isfinite(w_f32.grad).all())

    def test_conflicting_backend_reenable_raises(self):
        """Re-enabling batch-invariant mode with a different backend raises RuntimeError."""
        code = (
            "from torchtitan.distributed.batch_invariant import set_batch_invariance\n"
            "set_batch_invariance(True, backend='batch_invariant_ops')\n"
            "try:\n"
            "    set_batch_invariance(True, backend='invariant_kernel')\n"
            "except RuntimeError as e:\n"
            "    assert 'already enabled' in str(e)\n"
            "else:\n"
            "    raise AssertionError('Expected RuntimeError on conflicting backend')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen3DebugInvariantKernel(bitwise_parity.BitwiseParityTestBase):
    """1-GPU random-weight Qwen3 trainer-vs-vLLM parity with invariant_kernel backend (CI-safe)."""

    __test__ = True
    config_fn = staticmethod(
        lambda: _qwen3_1gpu_ik_config(
            rl_grpo_qwen3_moe_debug_varlen_batch_invariant, "debugmodel"
        )
    )
    attn_backend = "varlen"
    sync_weights_from_trainer = True
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 16


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen306BInvariantKernel(bitwise_parity.BitwiseParityTestBase):
    """1-GPU real-weight Qwen3-0.6B trainer-vs-vLLM parity with invariant_kernel backend."""

    __test__ = True
    config_fn = staticmethod(
        lambda: _qwen3_1gpu_ik_config(rl_grpo_qwen3_0_6b_varlen_batch_invariant, "0.6B")
    )
    attn_backend = "varlen"
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 16


if __name__ == "__main__":
    unittest.main()
