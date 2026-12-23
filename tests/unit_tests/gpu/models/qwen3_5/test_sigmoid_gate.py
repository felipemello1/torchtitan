# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.qwen3_5.moe import gated_activation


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

        self.activation_fn = SwiGLU.Config().build()
        self.output_gate = randn(1024, 1).requires_grad_()
        self.gate_up = randn(1024, 2, 1024).requires_grad_()
        self.grad_output = randn(1024, 1024)

    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_forward_and_backward_match_reference(self):
        output = gated_activation(self.activation_fn, self.gate_up, self.output_gate)
        grads = torch.autograd.grad(
            output, (self.output_gate, self.gate_up), self.grad_output
        )

        # Like the compiled region, compute swiglu * sigmoid in fp32.
        gate, up = self.gate_up.float().unbind(dim=-2)
        reference = (
            torch.nn.functional.silu(gate)
            * up
            * torch.sigmoid(self.output_gate.float())
        ).bfloat16()
        reference_grads = torch.autograd.grad(
            reference, (self.output_gate, self.gate_up), self.grad_output
        )

        torch.testing.assert_close(output, reference)
        for grad, reference_grad in zip(grads, reference_grads, strict=True):
            torch.testing.assert_close(grad, reference_grad)

    def test_forward_and_backward_are_batch_invariant(self):
        output = gated_activation(self.activation_fn, self.gate_up, self.output_gate)
        grads = torch.autograd.grad(
            output, (self.output_gate, self.gate_up), self.grad_output
        )

        # An uneven split (37 + 987 rows) at the 397B shared expert's hidden size, F = 1024.
        split_sizes = [37, 987]
        split_results = []
        for output_gate, gate_up, grad_output in zip(
            self.output_gate.detach().split(split_sizes),
            self.gate_up.detach().split(split_sizes),
            self.grad_output.split(split_sizes),
            strict=True,
        ):
            output_gate.requires_grad_()
            gate_up.requires_grad_()
            split_output = gated_activation(self.activation_fn, gate_up, output_gate)
            split_grads = torch.autograd.grad(
                split_output, (output_gate, gate_up), grad_output
            )
            split_results.append((split_output, *split_grads))

        for full, splits in zip((output, *grads), zip(*split_results), strict=True):
            self.assertTrue(torch.equal(full, torch.cat(splits)))


if __name__ == "__main__":
    unittest.main()
