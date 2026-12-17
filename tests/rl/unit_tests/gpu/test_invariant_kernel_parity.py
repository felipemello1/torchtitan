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
    rl_grpo_qwen3_5_debug_varlen_batch_invariant,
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
class TestInvariantKernelHiMidLoLinear(unittest.TestCase):
    """Verify HiMidLoLinear uses 0-ULP bf16->fp32 forward and fast bf16-piece backward."""

    @classmethod
    def setUpClass(cls):
        cls._prev_deterministic = torch.are_deterministic_algorithms_enabled()
        set_batch_invariance(True, backend="invariant_kernel")
        torch.use_deterministic_algorithms(True)
        assert is_invariant_kernel_enabled()

    @classmethod
    def tearDownClass(cls):
        torch.use_deterministic_algorithms(cls._prev_deterministic)

    def test_himidlo_0ulp_forward_and_fast_backward_wide_and_narrow(self):
        """LM-head (wide, including in-place wgrad accum) and router (narrow) paths match 0-ULP."""
        import torchtitan.models.common.linear.hi_mid_lo_linear as hml_mod
        from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear

        with (
            mock.patch.object(
                hml_mod,
                "bf16_mm_invariant_kernel",
                wraps=ik_mod.bf16_mm_invariant_kernel,
            ) as fwd_spy,
            mock.patch.object(
                hml_mod,
                "_fp32_backward",
                side_effect=AssertionError(
                    "_fp32_backward must not run under invariant_kernel"
                ),
            ),
        ):
            # Wide (LM head: O > T) and narrow (router: T > O).
            for in_features, out_features, num_tokens in (
                (256, 4096, 128),
                (256, 64, 128),
            ):
                torch.manual_seed(0)
                layer = (
                    HiMidLoLinear.Config(
                        in_features=in_features,
                        out_features=out_features,
                        inplace_wgrad_accum=True,
                    )
                    .build()
                    .to(device="cuda", dtype=torch.bfloat16)
                )
                with torch.no_grad():
                    layer.weight.normal_(0.0, 0.02)
                x_full = torch.randn(
                    num_tokens, in_features, device="cuda", dtype=torch.bfloat16
                )
                with torch.no_grad():
                    ref_1 = layer(x_full[:1])
                    out_n = layer(x_full)
                    self.assertEqual(ref_1.dtype, torch.float32)
                    self.assertTrue(
                        torch.equal(ref_1, out_n[:1]),
                        f"HiMidLoLinear 0-ULP mismatch for ({in_features} -> {out_features})",
                    )
                    empty = ik_mod.bf16_mm_invariant_kernel(
                        x_full[:0], layer.weight.T, output_dtype=torch.float32
                    )
                    self.assertEqual(tuple(empty.shape), (0, out_features))
                    self.assertEqual(empty.dtype, torch.float32)

                # Two backward chunks exercise both initial grad_weight and in-place addmm accum.
                x_a = x_full[: num_tokens // 2].clone().requires_grad_(True)
                x_b = x_full[num_tokens // 2 :].clone().requires_grad_(True)
                out_a = layer(x_a)
                out_a.square().mean().backward()
                out_b = layer(x_b)
                out_b.square().mean().backward()
                self.assertIsNotNone(x_a.grad)
                self.assertIsNotNone(x_b.grad)
                self.assertIsNotNone(layer.weight.grad)
                self.assertTrue(torch.isfinite(x_a.grad).all())
                self.assertTrue(torch.isfinite(layer.weight.grad).all())

                # Verify both dx and accumulated dw against fp64 CPU reference across both chunks.
                ref_w = layer.weight.detach().cpu().double().requires_grad_(True)
                ref_xa = x_a.detach().cpu().double().requires_grad_(True)
                ref_xb = x_b.detach().cpu().double().requires_grad_(True)
                (
                    (ref_xa @ ref_w.T).square().mean()
                    + (ref_xb @ ref_w.T).square().mean()
                ).backward()
                rel_dx = (
                    x_b.grad.cpu().double() - ref_xb.grad
                ).norm() / ref_xb.grad.norm()
                rel_dw = (
                    layer.weight.grad.cpu().double() - ref_w.grad
                ).norm() / ref_w.grad.norm()
                self.assertLess(rel_dx.item(), 5e-3)
                self.assertLess(rel_dw.item(), 5e-3)

            self.assertGreater(fwd_spy.call_count, 0)


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestInvariantKernelLogprobs(unittest.TestCase):
    """Verify 0-ULP selected_logprobs parity between trainer and generator calls."""

    @classmethod
    def setUpClass(cls):
        set_batch_invariance(True, backend="invariant_kernel")
        assert is_invariant_kernel_enabled()

    def test_trainer_vs_generator_logprobs_0ulp_across_grid_thresholds(self):
        """Trainer (grad, return_entropy=True, T=0.8) matches generator (div_, no-grad) bit for bit."""
        from torchtitan.components.loss import compute_logprobs, IGNORE_INDEX

        torch.manual_seed(0)
        with mock.patch.object(
            ik_mod, "_selected_logprobs", wraps=ik_mod._selected_logprobs
        ) as lp_spy:
            for vocab_size in (151936, 248320):
                for dtype in (torch.bfloat16, torch.float32):
                    logits_full = torch.randn(
                        4097, vocab_size, device="cuda", dtype=dtype
                    )
                    labels_full = torch.randint(
                        0, vocab_size, (4097,), device="cuda", dtype=torch.int64
                    )
                    # Row 0: -inf masked kept-set row (top-k/top-p sampling).
                    logits_full[0, :] = -torch.inf
                    logits_full[0, labels_full[0]] = 1.5
                    logits_full[0, (labels_full[0] + 1) % vocab_size] = 0.5
                    # Row 2: ignored label sentinel.
                    labels_full[2] = IGNORE_INDEX

                    for rows in (1, 64, 65, 4096, 4097):
                        logits = logits_full[:rows].clone().requires_grad_(True)
                        labels = labels_full[:rows]
                        temp = torch.full(
                            (rows,), 0.8, device="cuda", dtype=torch.float32
                        )

                        trainer_lp, trainer_ent = compute_logprobs(
                            logits,
                            labels,
                            vocab_parallel_group=None,
                            return_entropy=True,
                            temperature=temp,
                        )
                        with torch.no_grad():
                            gen_logits = logits.detach().float().div(temp.unsqueeze(-1))
                            gen_lp = compute_logprobs(
                                gen_logits,
                                labels,
                                vocab_parallel_group=None,
                                return_entropy=False,
                            )
                        self.assertTrue(
                            torch.equal(trainer_lp.detach(), gen_lp),
                            f"logprob mismatch at V={vocab_size}, dtype={dtype}, rows={rows}",
                        )
                        self.assertEqual(trainer_ent.shape, (rows,))
                        if rows >= 3:
                            self.assertEqual(trainer_lp[2].item(), 0.0)
            self.assertGreater(lp_spy.call_count, 0)

        # Truly unaligned contiguous logits (offset by 1 element -> data_ptr() % 16 != 0).
        buf = torch.randn(1 + 65 * 151936, device="cuda", dtype=torch.bfloat16)
        unaligned = buf[1:].view(65, 151936)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        labels_u = torch.randint(0, 151936, (65,), device="cuda", dtype=torch.int64)
        lp_u = compute_logprobs(unaligned, labels_u, vocab_parallel_group=None)
        lp_a = compute_logprobs(unaligned.clone(), labels_u, vocab_parallel_group=None)
        self.assertTrue(torch.equal(lp_u, lp_a))

    def test_selected_logprobs_backward_matches_cross_entropy(self):
        """Autograd gradients match F.cross_entropy in FP32 and BF16 and zero ignored rows."""
        from torchtitan.components.loss import compute_logprobs, IGNORE_INDEX

        torch.manual_seed(2)
        for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            logits_base = torch.randn(32, 151936, device="cuda", dtype=dtype)
            labels = torch.randint(0, 151936, (32,), device="cuda", dtype=torch.int64)
            labels[0] = IGNORE_INDEX

            logits_ik = logits_base.clone().requires_grad_(True)
            lp_ik = compute_logprobs(logits_ik, labels, vocab_parallel_group=None)
            lp_ik.sum().backward()

            logits_ref = logits_base.clone().requires_grad_(True)
            lp_ref = -torch.nn.functional.cross_entropy(
                logits_ref.float(), labels, reduction="none", ignore_index=IGNORE_INDEX
            )
            lp_ref.sum().backward()

            torch.testing.assert_close(lp_ik, lp_ref, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(
                logits_ik.grad.float(), logits_ref.grad.float(), atol=atol, rtol=atol
            )
            self.assertEqual(logits_ik.grad[0].abs().max().item(), 0.0)


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestInvariantKernelGDN(unittest.TestCase):
    """Verify Causal-WY GDN trainer kernel dispatch, empty-input handling, and gradients."""

    @classmethod
    def setUpClass(cls):
        set_batch_invariance(True, backend="invariant_kernel")
        assert is_invariant_kernel_enabled()

    def test_inner_gdn_uses_causal_wy_and_handles_empty_input(self):
        """InnerGDN executes invariant_kernel Causal-WY (not Attention Gym) and handles T=0."""
        from torchtitan.models.common.attention.attention import VarlenAttentionMetadata
        from torchtitan.models.common.attention.gdn import GDNKernel, InnerGDN
        from torchtitan.models.common.attention.linear_attention import (
            LinearAttentionMetadata,
        )

        torch.manual_seed(0)
        hk, hv, d = 16, 32, 128
        conv_dim = (2 * hk + hv) * d
        seq_len = 135

        mixed = torch.randn(
            seq_len, conv_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        a = torch.randn(
            seq_len, hv, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        b = torch.randn(
            seq_len, hv, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        conv_q = (
            (torch.randn(hk * d, 1, 4, device="cuda", dtype=torch.bfloat16) * 0.1)
            .detach()
            .requires_grad_(True)
        )
        conv_k = (
            (torch.randn(hk * d, 1, 4, device="cuda", dtype=torch.bfloat16) * 0.1)
            .detach()
            .requires_grad_(True)
        )
        conv_v = (
            (torch.randn(hv * d, 1, 4, device="cuda", dtype=torch.bfloat16) * 0.1)
            .detach()
            .requires_grad_(True)
        )
        a_log = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.1
        dt_bias = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.1

        inner = (
            InnerGDN.Config(conv_kernel_size=4, kernel=GDNKernel.Config())
            .build()
            .cuda()
        )
        cu = torch.tensor([0, 65, seq_len], dtype=torch.int32, device="cuda")
        meta = LinearAttentionMetadata(
            varlen=VarlenAttentionMetadata(
                cu_seq_q=cu, cu_seq_k=cu, max_q=70, max_k=70
            ),
            num_conv_history_tokens=3,
        )

        with mock.patch.object(
            ik_mod, "_causal_wy_gdn", wraps=ik_mod._causal_wy_gdn
        ) as gdn_spy:
            out = inner(
                mixed,
                a,
                b,
                conv_q,
                conv_k,
                conv_v,
                a_log,
                dt_bias,
                key_head_dim=d,
                value_head_dim=d,
                attention_metadata=meta,
            )
            self.assertEqual(gdn_spy.call_count, 1)

        out.float().square().mean().backward()
        self.assertIsNotNone(mixed.grad)
        self.assertTrue(torch.isfinite(mixed.grad).all())
        self.assertIsNotNone(conv_q.grad)

        # Empty microbatch T=0 returns empty [0, hv, d] cleanly.
        empty_cu = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
        empty_meta = LinearAttentionMetadata(
            varlen=VarlenAttentionMetadata(
                cu_seq_q=empty_cu, cu_seq_k=empty_cu, max_q=0, max_k=0
            ),
            num_conv_history_tokens=3,
        )
        with torch.no_grad():
            empty_out = inner(
                mixed[:0].detach(),
                a[:0].detach(),
                b[:0].detach(),
                conv_q.detach(),
                conv_k.detach(),
                conv_v.detach(),
                a_log,
                dt_bias,
                key_head_dim=d,
                value_head_dim=d,
                attention_metadata=empty_meta,
            )
        self.assertEqual(tuple(empty_out.shape), (0, hv, d))


def _qwen3_5_debug_tp2_ik_config():
    config = _with_invariant_kernel_backend(
        rl_grpo_qwen3_5_debug_varlen_batch_invariant()
    )
    return dataclasses.replace(
        config,
        trainer=dataclasses.replace(
            config.trainer,
            parallelism=dataclasses.replace(
                config.trainer.parallelism, data_parallel_shard_degree=1
            ),
        ),
    )


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen35DebugInvariantKernel(
    bitwise_parity.TestBitwiseParityQwen35DebugVarlen
):
    """2-GPU TP=2 random-weight Qwen3.5 Causal-WY GDN parity (FULL decode graphs + reload)."""

    __test__ = True
    config_fn = staticmethod(_qwen3_5_debug_tp2_ik_config)


def _qwen3_5_1gpu_ik_config(
    flavor: str,
    hf_assets_path: str,
    *,
    max_num_batched_tokens: int | None = None,
):
    from torchtitan.models.qwen3_5 import (
        build_model_config as build_qwen3_5_model_config,
    )
    from torchtitan_recipes.rl.model_configs import build_rl_model_configs

    config = _with_invariant_kernel_backend(
        rl_grpo_qwen3_5_debug_varlen_batch_invariant(seq_len=1024)
    )
    trainer_p = dataclasses.replace(
        config.trainer.parallelism,
        data_parallel_shard_degree=1,
        tensor_parallel_degree=1,
    )
    gen_p = dataclasses.replace(
        config.generator.parallelism,
        data_parallel_degree=1,
        tensor_parallel_degree=1,
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_qwen3_5_model_config,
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
        hf_assets_path=hf_assets_path,
        trainer=dataclasses.replace(
            config.trainer, model=trainer_model, parallelism=trainer_p
        ),
        generator=dataclasses.replace(
            config.generator,
            model=generator_model,
            parallelism=gen_p,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
    )


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen35ChunkedMixedInvariantKernel(
    bitwise_parity.BitwiseParityTestBase
):
    """1-GPU Qwen3.5 debug parity exercising 1-token prompt, chunked prefill (C=64), and mixed steps."""

    __test__ = True
    config_fn = staticmethod(
        lambda: _qwen3_5_1gpu_ik_config(
            "debugmodel",
            rl_grpo_qwen3_5_debug_varlen_batch_invariant(seq_len=1024).hf_assets_path,
            max_num_batched_tokens=64,
        )
    )
    attn_backend = "varlen"
    sync_weights_from_trainer = True
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 16

    def test_chunked_prefill_one_token_and_mixed_decode_parity(self):
        """Prompts of lengths 1, 63, and 135 under max_num_batched_tokens=64 match 2nd-pass prefill at 0-ULP."""
        prompts = [
            self.prompt_ids[0][:1],
            self.prompt_ids[1][:63],
            (self.prompt_ids[2] * 3)[:135],
        ]
        gen_ids, decode_lps = bitwise_parity.vllm_generate(
            self.engine, prompts, max_tokens=16
        )
        prefill_2nd_lps = bitwise_parity.vllm_2nd_pass_prefill(
            self.engine, prompts, gen_ids
        )
        for i in range(len(prompts)):
            self._assert_logprobs_equal(
                f"chunked/mixed seq {i} (len={len(prompts[i])})",
                decode_lps[i],
                prefill_2nd_lps[i],
                "Decode",
                "2ndPrefill",
            )


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen3508BInvariantKernel(bitwise_parity.BitwiseParityTestBase):
    """1-GPU real-weight Qwen3.5-0.8B Causal-WY GDN trainer-vs-vLLM parity."""

    __test__ = True
    config_fn = staticmethod(
        lambda: _qwen3_5_1gpu_ik_config("0.8B", "./assets/hf/Qwen3.5-0.8B-Base")
    )
    attn_backend = "varlen"
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 20


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen354BInvariantKernel(bitwise_parity.BitwiseParityTestBase):
    """1-GPU real-weight Qwen3.5-4B Causal-WY GDN trainer-vs-vLLM parity."""

    __test__ = True
    config_fn = staticmethod(
        lambda: _qwen3_5_1gpu_ik_config("4B", "./assets/hf/Qwen3.5-4B-Base")
    )
    attn_backend = "varlen"
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 20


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


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestInvariantKernelMoE(unittest.TestCase):
    """Verify 0-ULP SM100 SwiGLU MoE dispatch, backward across cutoffs, and fallback guards."""

    @classmethod
    def setUpClass(cls):
        set_batch_invariance(True, backend="invariant_kernel")
        assert is_invariant_kernel_enabled()

    def test_routed_experts_0ulp_and_backward_across_qwen_moe_shapes(self):
        """RoutedExperts hits swiglu_moe, matches bs=1 == bs=N at 0-ULP, and computes grads across cutoffs."""
        from torchtitan.models.common.activation import SwiGLU
        from torchtitan.models.common.linear import GroupedLinear
        from torchtitan.models.common.moe.moe import RoutedExperts
        from torchtitan.models.common.moe.token_dispatcher import (
            AllToAllTokenDispatcher,
        )

        # Covers Qwen3.5-35B/Qwen4-35B (256, 8, 2048, 512), Qwen3-30B (128, 8, 2048, 768),
        # and a small K=8 shape at M=1024 >= quack_cutoff for state-saved backward.
        with mock.patch.object(
            ik_mod, "_swiglu_moe", wraps=ik_mod._swiglu_moe
        ) as moe_spy:
            for num_experts, top_k, dim, hidden_dim, grad_m in (
                (256, 8, 2048, 512, 32),
                (128, 8, 2048, 768, 32),
                (16, 8, 256, 256, 1024),
            ):
                torch.manual_seed(0)
                experts = (
                    RoutedExperts.Config(
                        w13=GroupedLinear.Config(
                            group_size=num_experts,
                            in_features=dim,
                            out_features=hidden_dim,
                            num_linears=2,
                        ),
                        w2=GroupedLinear.Config(
                            group_size=num_experts,
                            in_features=hidden_dim,
                            out_features=dim,
                            num_linears=1,
                        ),
                        token_dispatcher=AllToAllTokenDispatcher.Config(
                            num_experts=num_experts, top_k=top_k
                        ),
                        activation_fn=SwiGLU.Config(),
                    )
                    .build()
                    .to(device="cuda", dtype=torch.bfloat16)
                )
                with torch.no_grad():
                    experts.w13.weight.normal_(0.0, 0.02)
                    experts.w2.weight.normal_(0.0, 0.02)

                m_max = max(128, grad_m)
                x_full = torch.randn(m_max, dim, device="cuda", dtype=torch.bfloat16)
                logits = torch.randn(
                    m_max, num_experts, device="cuda", dtype=torch.float32
                )
                probs = torch.softmax(logits, dim=-1)
                scores, ids = torch.topk(probs, k=top_k, dim=-1)
                scores = scores / scores.sum(dim=-1, keepdim=True)
                rmap = torch.zeros(
                    m_max, num_experts, dtype=torch.bool, device="cuda"
                ).scatter_(-1, ids, True)

                with torch.no_grad():
                    ref_1 = experts(x_full[:1], scores[:1], ids[:1], rmap[:1])
                    out_128 = experts(x_full[:128], scores[:128], ids[:128], rmap[:128])
                    self.assertTrue(
                        torch.equal(ref_1, out_128[:1]),
                        f"MoE 0-ULP mismatch for (E={num_experts}, K={top_k}, H={dim}, I={hidden_dim})",
                    )
                    empty = experts(x_full[:0], scores[:0], ids[:0], rmap[:0])
                    self.assertEqual(tuple(empty.shape), (0, dim))

                x_grad = x_full[:grad_m].clone().requires_grad_(True)
                s_grad = scores[:grad_m].clone().requires_grad_(True)
                out_g = experts(x_grad, s_grad, ids[:grad_m], rmap[:grad_m])
                # Trainer grad path (including state-saved M >= quack_cutoff) == generator no-grad M=1.
                self.assertTrue(
                    torch.equal(out_g.detach()[:1], ref_1),
                    f"MoE grad vs no-grad 0-ULP mismatch for (E={num_experts}, K={top_k}, M={grad_m})",
                )
                out_g.float().square().mean().backward()
                self.assertIsNotNone(x_grad.grad)
                self.assertIsNotNone(s_grad.grad)
                self.assertIsNotNone(experts.w13.weight.grad)
                self.assertIsNotNone(experts.w2.weight.grad)
                self.assertTrue(torch.isfinite(x_grad.grad).all())
                self.assertTrue(torch.isfinite(experts.w13.weight.grad).all())
            self.assertEqual(moe_spy.call_count, 9)

    def test_subclass_experts_and_sharded_ep_fall_back_without_calling_swiglu_moe(self):
        """GroupedLinear subclasses and sharded EP experts must bypass swiglu_moe."""
        from torchtitan.models.common.activation import SwiGLU
        from torchtitan.models.common.linear import GroupedLinear
        from torchtitan.models.common.moe.moe import RoutedExperts
        from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher

        class _GroupedLinearSubclass(GroupedLinear):
            @dataclasses.dataclass(kw_only=True, slots=True)
            class Config(GroupedLinear.Config):
                pass

        sub_experts = (
            RoutedExperts.Config(
                w13=_GroupedLinearSubclass.Config(
                    group_size=16, in_features=64, out_features=64, num_linears=2
                ),
                w2=GroupedLinear.Config(
                    group_size=16, in_features=64, out_features=64, num_linears=1
                ),
                token_dispatcher=LocalTokenDispatcher.Config(num_experts=16, top_k=8),
                activation_fn=SwiGLU.Config(),
            )
            .build()
            .to(device="cuda", dtype=torch.bfloat16)
        )
        x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        scores = torch.full((4, 8), 0.125, device="cuda", dtype=torch.float32)
        ids = torch.arange(8, device="cuda").unsqueeze(0).expand(4, 8).contiguous()
        rmap = torch.zeros(4, 16, dtype=torch.bool, device="cuda").scatter_(
            -1, ids, True
        )

        with mock.patch.object(
            ik_mod,
            "_swiglu_moe",
            side_effect=AssertionError("swiglu_moe must not run on fallback cases"),
        ):
            with torch.no_grad():
                out = sub_experts(x, scores, ids, rmap)
            self.assertEqual(tuple(out.shape), (4, 64))

            # Sharded-expert case (E_local=16 < E_global=32): must bypass swiglu_moe.
            plain_experts = (
                RoutedExperts.Config(
                    w13=GroupedLinear.Config(
                        group_size=16, in_features=64, out_features=64, num_linears=2
                    ),
                    w2=GroupedLinear.Config(
                        group_size=16, in_features=64, out_features=64, num_linears=1
                    ),
                    token_dispatcher=LocalTokenDispatcher.Config(
                        num_experts=16, top_k=8
                    ),
                    activation_fn=SwiGLU.Config(),
                )
                .build()
                .to(device="cuda", dtype=torch.bfloat16)
            )
            rmap_global = torch.zeros(4, 32, dtype=torch.bool, device="cuda").scatter_(
                -1, ids, True
            )
            with mock.patch.object(
                plain_experts.token_dispatcher,
                "dispatch",
                return_value=(
                    x,
                    torch.tensor(
                        [1, 1, 1, 1] + [0] * 12, device="cuda", dtype=torch.int32
                    ),
                    None,
                ),
            ), mock.patch.object(
                plain_experts.token_dispatcher,
                "combine",
                side_effect=lambda routed, _md, _x: routed,
            ):
                with torch.no_grad():
                    out_ep = plain_experts(x, scores, ids, rmap_global)
            self.assertEqual(tuple(out_ep.shape), (4, 64))


def _qwen3_5_moe_debug_1gpu_ik_config():
    debug_base = rl_grpo_qwen3_5_debug_varlen_batch_invariant(seq_len=1024)
    config = _qwen3_5_1gpu_ik_config("debugmodel_moe", debug_base.hf_assets_path)
    # Use E=16, top_k=8 so both trainer and generator hit invariant_kernel.ops.moe.swiglu_moe
    # (which requires top_k in (8, 10)).
    for model_cfg in (config.trainer.model, config.generator.model):
        new_layers = []
        for layer in model_cfg.layers:
            moe = layer.feed_forward
            new_moe = dataclasses.replace(
                moe,
                num_experts=16,
                router=dataclasses.replace(
                    moe.router,
                    num_experts=16,
                    top_k=8,
                    gate=dataclasses.replace(moe.router.gate, out_features=16),
                ),
                routed_experts=dataclasses.replace(
                    moe.routed_experts,
                    w13=dataclasses.replace(moe.routed_experts.w13, group_size=16),
                    w2=dataclasses.replace(moe.routed_experts.w2, group_size=16),
                    token_dispatcher=dataclasses.replace(
                        moe.routed_experts.token_dispatcher,
                        num_experts=16,
                        top_k=8,
                    ),
                ),
            )
            new_layers.append(dataclasses.replace(layer, feed_forward=new_moe))
        model_cfg.layers = new_layers
    return config


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen35MoEDebugInvariantKernel(
    bitwise_parity.BitwiseParityTestBase
):
    """1-GPU random-weight Qwen3.5 MoE (E=16, K=8: GDN + SwiGLU MoE + FA4) parity (CI-safe)."""

    __test__ = True
    config_fn = staticmethod(_qwen3_5_moe_debug_1gpu_ik_config)
    attn_backend = "varlen"
    sync_weights_from_trainer = True
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 16

    def test_swiglu_moe_kernel_runs_in_model_forward(self):
        """Confirm the CI debug MoE actually executes invariant_kernel.ops.moe.swiglu_moe."""
        with (
            mock.patch.object(
                ik_mod, "_swiglu_moe", wraps=ik_mod._swiglu_moe
            ) as moe_spy,
            type(self).parallelism_context.activate_spmd(),
            torch.no_grad(),
        ):
            bitwise_parity.compute_trainer_prefill_logprobs(
                self.model,
                self.prompt_ids[:1],
                self.device,
                attn_backend=self.attn_backend,
            )
        self.assertGreater(moe_spy.call_count, 0)


def _qwen3_5_35b_1gpu_ik_config():
    config = _qwen3_5_1gpu_ik_config("35B-A3B", "./assets/hf/Qwen3.5-35B-A3B-Base")
    # Trainer FP32 (~140 GB) + vLLM BF16 (~70 GB) share one 284 GB GB300 in this test.
    return dataclasses.replace(
        config,
        generator=dataclasses.replace(config.generator, gpu_memory_limit=0.35),
    )


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen3535BA3BInvariantKernel(
    bitwise_parity.BitwiseParityTestBase
):
    """1-GPU real-weight Qwen3.5-35B-A3B MoE trainer-vs-vLLM 0-ULP parity on GB300."""

    __test__ = True
    config_fn = staticmethod(_qwen3_5_35b_1gpu_ik_config)
    attn_backend = "varlen"
    BATCH_SIZE = 2
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 12


def _qwen3_5_debug_compiled_regions_1gpu_ik_config():
    from torchtitan.models.qwen3_5 import build_model_config as build_qwen3_5

    debug_base = rl_grpo_qwen3_5_debug_varlen_batch_invariant(seq_len=1024)
    config = _qwen3_5_1gpu_ik_config("debugmodel", debug_base.hf_assets_path)
    default_regions = build_qwen3_5(
        "debugmodel",
        parallelism=config.trainer.parallelism,
        seq_len=1024,
        attn_backend="varlen",
    ).local_compile.regions
    batch_invariant_regions = {
        "fused_binary_activation",
        "rope",
        "fp32_to_bf16_split",
        "gdn_split_in_proj",
        "partial_rope",
        "shared_expert_gate",
        "attn_output_gate",
        "gdn_gate",
    }
    kept = [r for r in default_regions if r in batch_invariant_regions]
    assert kept, "Expected at least one batch-invariant local_compile region"
    config.trainer.model.local_compile.regions = list(kept)
    config.generator.model.local_compile.regions = list(kept)
    return config


@unittest.skipUnless(
    _HAS_BLACKWELL,
    "Requires Blackwell (SM100/SM103) CUDA GPU",
)
class TestBitwiseParityQwen35DebugCompiledRegionsInvariantKernel(
    bitwise_parity.BitwiseParityTestBase
):
    """1-GPU Qwen3.5 debug parity with batch-invariant local_compile regions enabled (CI-safe)."""

    __test__ = True
    config_fn = staticmethod(_qwen3_5_debug_compiled_regions_1gpu_ik_config)
    attn_backend = "varlen"
    sync_weights_from_trainer = True
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 16


if __name__ == "__main__":
    unittest.main()
