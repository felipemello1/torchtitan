# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn.functional as F

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.qwen3_5.moe import ScalarGateLinear, sigmoid_gate


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSigmoidGateLocalCompile(unittest.TestCase):
    def setUp(self):
        LocalCompileConfig(regions=["shared_expert_gate"]).apply()
        # A local generator leaves the global RNG stream unchanged for later tests.
        generator = torch.Generator(device="cuda").manual_seed(0)

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(
                *shape, device="cuda", dtype=torch.bfloat16, generator=generator
            )

        self.gate = randn(64, 1).requires_grad_()
        self.out = randn(64, 128).requires_grad_()
        self.grad_output = randn(64, 128)

    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_forward_and_backward_match_reference(self):
        output = sigmoid_gate(self.gate, self.out)
        grads = torch.autograd.grad(output, (self.gate, self.out), self.grad_output)

        # Like the compiled region, keep the sigmoid in fp32 (eager rounds it to bf16).
        reference = (torch.sigmoid(self.gate.float()) * self.out.float()).bfloat16()
        reference_grads = torch.autograd.grad(
            reference, (self.gate, self.out), self.grad_output
        )

        torch.testing.assert_close(output, reference)
        for grad, reference_grad in zip(grads, reference_grads, strict=True):
            torch.testing.assert_close(grad, reference_grad)

    def test_forward_and_backward_are_batch_invariant(self):
        output = sigmoid_gate(self.gate, self.out)
        grads = torch.autograd.grad(output, (self.gate, self.out), self.grad_output)

        split_results = []
        for gate, out, grad_output in zip(
            self.gate.detach().chunk(2),
            self.out.detach().chunk(2),
            self.grad_output.chunk(2),
            strict=True,
        ):
            gate.requires_grad_()
            out.requires_grad_()
            split_output = sigmoid_gate(gate, out)
            split_grads = torch.autograd.grad(split_output, (gate, out), grad_output)
            split_results.append((split_output, *split_grads))

        for full, splits in zip((output, *grads), zip(*split_results), strict=True):
            self.assertTrue(torch.equal(full, torch.cat(splits)))

    def test_scalar_gate_linear_matches_f_linear_bitwise(self):
        LocalCompileConfig(regions=["shared_expert_gate_dgrad"]).apply()
        gen = torch.Generator(device="cuda").manual_seed(7)
        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
        w = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
        dy = torch.randn(128, 1, device="cuda", dtype=torch.bfloat16, generator=gen)

        x_ref = x.clone().requires_grad_()
        w_ref = w.clone().requires_grad_()
        y_ref = F.linear(x_ref, w_ref)
        dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), dy)

        gate = (
            ScalarGateLinear.Config(in_features=256, out_features=1)
            .build()
            .to(device="cuda", dtype=torch.bfloat16)
        )
        with torch.no_grad():
            gate.weight.copy_(w)
        x_fast = x.clone().requires_grad_()
        y_fast = gate(x_fast)
        dx_fast, dw_fast = torch.autograd.grad(y_fast, (x_fast, gate.weight), dy)

        self.assertTrue(torch.equal(y_fast, y_ref))
        self.assertTrue(torch.equal(dx_fast, dx_ref))
        self.assertTrue(torch.equal(dw_fast, dw_ref))


if __name__ == "__main__":
    unittest.main()
