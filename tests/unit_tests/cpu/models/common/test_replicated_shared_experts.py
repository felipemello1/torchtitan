# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared experts replicated across TP train like TP-sharded ones, on 4 CPU ranks."""

import copy
from unittest import mock

import spmd_types as spmd
import torch
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import ReplicateSharedExpertsTransform
from torchtitan.distributed.fsdp import linear_param_shard_placements, resolve_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.decoder_sharding import dense_sequence_parallel_placement
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.moe import MoE
from torchtitan.models.deepseek_v3 import build_model_config as build_deepseek_v3
from torchtitan.models.qwen3_5 import build_model_config as build_qwen3_5

_DP, _TP = 2, 2
_TOKENS_PER_RANK = 6


class TestReplicatedSharedExperts(DTensorTestBase):
    device_type = "cpu"

    @property
    def world_size(self) -> int:
        return _DP * _TP

    def _parallelism_context(self) -> ParallelismContext:
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=_DP,
            cp=1,
            tp=_TP,
            pp=1,
            ep=_TP,
            world_size=self.world_size,
            enable_sequence_parallel=True,
        )
        with mock.patch(
            "torchtitan.distributed.parallelism_context.device_type", "cpu"
        ):
            parallelism_context.build_mesh()
        return parallelism_context

    def _forward_backward(
        self,
        config: DenseFeedForward.Config,
        parallelism_context: ParallelismContext,
    ) -> dict[str, torch.Tensor]:
        """Return this rank's output and input gradient, and the full weight gradients."""
        with parallelism_context.activate_spmd():
            shared_experts = config.build().double()
            # Every rank draws the same full weights, then keeps its TP and FSDP shards.
            torch.manual_seed(0)
            with torch.no_grad():
                for parameter in shared_experts.parameters():
                    parameter.normal_(std=0.1)
            shared_experts._parallelize(parallelism_context)
            mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
            fully_shard(
                shared_experts,
                mesh=mesh,
                dp_mesh_dims=dp_mesh_dims,
                shard_placement_fn=linear_param_shard_placements(shared_experts).get,
            )
            for module in shared_experts.modules():
                if isinstance(module, FSDPModule):
                    # Gloo has no premultiplied sum.
                    module.set_force_sum_reduction_for_comms(True)

        torch.manual_seed(1 + self.rank)
        x_TD = torch.randn(_TOKENS_PER_RANK, config.w13.in_features).double()
        output_grad_TD = torch.randn_like(x_TD)
        x_TD.requires_grad_()
        with parallelism_context.activate_spmd(typechecking=True):
            spmd.assert_type(x_TD, dense_sequence_parallel_placement())
            spmd.assert_type(output_grad_TD, dense_sequence_parallel_placement())
            output_TD = shared_experts(x_TD)
            output_TD.backward(output_grad_TD)

        assert x_TD.grad is not None
        tensors = {"output": output_TD.detach(), "input gradient": x_TD.grad}
        for name, parameter in shared_experts.named_parameters():
            tensors[f"{name} gradient"] = parameter.grad.full_tensor()
        return tensors

    @with_comms
    def test_matches_tp_sharded_without_tp_collectives(self):
        parallelism_context = self._parallelism_context()
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=_DP,
            tensor_parallel_degree=_TP,
            expert_parallel_degree=_TP,
        )
        model_configs = {
            "deepseek_v3": build_deepseek_v3("debugmodel", parallelism=parallelism),
            # Its shared experts also have a sigmoid gate.
            "qwen3_5": build_qwen3_5("debugmodel_moe", parallelism=parallelism),
        }
        for name, model_config in model_configs.items():
            with self.subTest(model=name):
                _, moe, _, _ = next(model_config.traverse(MoE.Config))
                sharded = copy.deepcopy(moe.shared_experts)
                ReplicateSharedExpertsTransform().transform(moe)

                expected = self._forward_backward(sharded, parallelism_context)
                with mock.patch.object(
                    spmd, "redistribute", side_effect=AssertionError
                ):
                    actual = self._forward_backward(
                        moe.shared_experts, parallelism_context
                    )

                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
