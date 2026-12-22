# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re
from collections import defaultdict
from typing import Any, cast
from unittest import mock

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp_lifecycle import routed_expert_param_groups
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.base.module import Module
from torchtitan.models.qwen3 import build_model_config
from torchtitan.training_engine import TrainingEngine

_NUM_LAYERS = 2
_NUM_MICROBATCHES = 3
_SEQ_LEN = 16


class _NoAttention(Module):
    """Stands in for attention, whose backends need CUDA."""

    def forward(self, x_TD, *args, **kwargs):
        return torch.zeros_like(x_TD)


class _MoETrainer:
    """Trains a small MoE decoder on CPU with ``TrainingEngine``'s forward-backward.

    ``fsdp_events`` holds what each FSDP parameter group did in the last step, in
    order, e.g. ``{"layers.0 experts": ["gather", "reshard"], "norm": [...]}``.
    """

    def __init__(
        self,
        storage_sharding: FullyShardConfig,
        parallelism_context: ParallelismContext,
    ):
        parallelism = ParallelismConfig(
            data_parallel_replicate_degree=parallelism_context.dp_replicate,
            data_parallel_shard_degree=parallelism_context.dp_shard,
            expert_parallel_degree=parallelism_context.ep,
            enable_sequence_parallel=False,
            storage_sharding=storage_sharding,
        )
        parallelism_context.storage_sharding = storage_sharding

        model_config = build_model_config(
            "debugmodel_moe", parallelism=parallelism, seq_len=_SEQ_LEN
        )
        model_config.layers = model_config.layers[:_NUM_LAYERS]
        # The in-place weight-gradient path needs a CUDA-only matmul.
        model_config.lm_head.inplace_wgrad_accum = False
        for layer in model_config.layers:
            moe = cast(Any, layer.feed_forward)
            moe.router.aux_loss = None
            moe.routed_experts.w13.out_features = 32
            moe.routed_experts.w2.in_features = 32
        with parallelism_context.activate_spmd():
            with torch.device("meta"):
                self.model = model_config.build()
                for layer in self.model.layers.values():
                    layer.attention = _NoAttention()
            self.model.parallelize(
                parallelism_context=parallelism_context,
                precision=PrecisionConfig(),
                parallelism=parallelism,
                local_compile=LocalCompileConfig(),
                activation_remat=None,
                dump_folder="",
            )
        self.model.to_empty(device="cpu")
        torch.manual_seed(42)
        with torch.no_grad():
            for parameter in self.model.parameters():
                # Large enough for one step's expert update to change the next loss.
                torch.nn.init.normal_(parameter, std=0.2)
        for module in self.model.modules():
            if isinstance(module, FSDPModule):
                # Gloo has no premultiplied sum.
                module.set_force_sum_reduction_for_comms(True)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.5, foreach=True)

        self.engine = object.__new__(TrainingEngine)
        self.engine.config = TrainingEngine.Config(
            parallelism=parallelism,
            training=TrainingConfig(disable_accelerator_graphs=True),
        )
        self.engine.parallelism_context = parallelism_context
        self.engine.model_parts = [self.model]
        self.engine.loss_fn = cast(Any, self._loss)
        self.engine._initialize_forward_backward()
        self.fsdp_events: dict[str, list[str]] = {}

    def _loss(self, logits, labels, *, global_loss_token_counts):
        loss = torch.nn.functional.cross_entropy(
            logits.float(), labels, reduction="sum"
        )
        return loss / global_loss_token_counts, {}

    def train_step(self, *, seed: int) -> torch.Tensor:
        self.optimizer.zero_grad()
        torch.manual_seed(seed)
        vocab_size = self.model.config.vocab_size
        microbatch_groups = [
            (
                torch.randint(vocab_size, (_SEQ_LEN,)),
                torch.randint(vocab_size, (_SEQ_LEN,)),
                {"positions": torch.arange(_SEQ_LEN), "attention_metadata": None},
                {},
            )
            for _ in range(_NUM_MICROBATCHES)
        ]

        events = defaultdict(list)
        to_unsharded = FSDPParamGroup._to_unsharded
        to_sharded = FSDPParamGroup._to_sharded

        def record_gather(group):
            if not group.is_unsharded:
                events[self._group_name(group)].append("gather")
            to_unsharded(group)

        def record_reshard(group):
            if not group.is_sharded:
                events[self._group_name(group)].append("reshard")
            to_sharded(group)

        with (
            mock.patch.object(FSDPParamGroup, "_to_unsharded", record_gather),
            mock.patch.object(FSDPParamGroup, "_to_sharded", record_reshard),
        ):
            loss, _ = self.engine._run_forward_backward(
                microbatch_groups, torch.tensor(_NUM_MICROBATCHES * _SEQ_LEN)
            )
        self.fsdp_events = dict(events)
        self.optimizer.step()
        return loss

    def expert_groups_state(self) -> list[tuple]:
        """Return each expert group's sharded state and reshard policy."""
        return [
            (
                group.is_sharded,
                group.post_forward_mesh_info,
                group.reshard_after_backward,
            )
            for group in routed_expert_param_groups(self.model)
        ]

    @staticmethod
    def _group_name(group: FSDPParamGroup) -> str:
        fqn = cast(str, group.fsdp_params[0]._param_fqn)
        layer = re.match(r"layers\.\d+", fqn)
        if layer is None:
            return fqn.split(".")[0]
        return f"{layer[0]} {'experts' if '.routed_experts.' in fqn else 'dense'}"


class TestKeepRoutedExpertsUnsharded(DTensorTestBase):
    """``keep_routed_experts_unsharded`` changes how often experts are gathered, but
    no loss and no updated parameter."""

    device_type = "cpu"

    @property
    def world_size(self):
        return 4

    def _parallelism_context(self, *, dp_replicate: int = 1) -> ParallelismContext:
        parallelism_context = ParallelismContext(
            dp_replicate=dp_replicate,
            dp_shard=self.world_size // dp_replicate,
            cp=1,
            tp=1,
            pp=1,
            ep=2,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        with mock.patch(
            "torchtitan.distributed.parallelism_context.device_type", "cpu"
        ):
            parallelism_context.build_mesh()
        return parallelism_context

    def _assert_same_parameters(self, actual: _MoETrainer, expected: _MoETrainer):
        for (name, parameter), (_, expected_parameter) in zip(
            actual.model.named_parameters(),
            expected.model.named_parameters(),
            strict=True,
        ):
            self.assertTrue(
                torch.equal(parameter.to_local(), expected_parameter.to_local()), name
            )

    @with_comms
    def test_training_matches_with_one_gather_per_step(self):
        torch.set_num_threads(1)
        experts = {f"layers.{i} experts" for i in range(_NUM_LAYERS)}
        # fully_shard rejects a second, equal mesh in one process, so cases share these.
        parallelism_contexts = {
            dp_replicate: self._parallelism_context(dp_replicate=dp_replicate)
            for dp_replicate in (1, 2)
        }

        # (dp_replicate, options). HSDP adds the dp_replicate axis to the expert mesh.
        cases = (
            (1, {}),
            (1, {"reshard_after_forward": "never"}),
            (1, {"defer_gradient_reduction": True}),
            (2, {}),
        )
        for dp_replicate, options in cases:
            with self.subTest(dp_replicate=dp_replicate, **options):
                parallelism_context = parallelism_contexts[dp_replicate]
                default = _MoETrainer(FullyShardConfig(**options), parallelism_context)
                keeping = _MoETrainer(
                    FullyShardConfig(keep_routed_experts_unsharded=True, **options),
                    parallelism_context,
                )
                expected_state = default.expert_groups_state()
                for step in range(2):
                    seed = 10 * step + self.rank
                    default_loss = default.train_step(seed=seed)
                    keeping_loss = keeping.train_step(seed=seed)

                    self.assertTrue(torch.equal(keeping_loss, default_loss))
                    self.assertLessEqual(experts, default.fsdp_events.keys())
                    self.assertEqual(
                        keeping.fsdp_events,
                        {
                            name: ["gather", "reshard"] if name in experts else events
                            for name, events in default.fsdp_events.items()
                        },
                    )
                    self.assertEqual(keeping.expert_groups_state(), expected_state)
                self._assert_same_parameters(keeping, default)

    @with_comms
    def test_failed_forward_reshards_and_restores_the_policy(self):
        torch.set_num_threads(1)
        parallelism_context = self._parallelism_context()
        # Under "never", FSDPParamGroup.reshard() does nothing during a forward.
        config = FullyShardConfig(
            keep_routed_experts_unsharded=True, reshard_after_forward="never"
        )
        failing = _MoETrainer(config, parallelism_context)
        expected = _MoETrainer(config, parallelism_context)
        expected_state = failing.expert_groups_state()

        # Fail in the second microbatch, inside the last block's forward.
        last_block = failing.model.layers[str(_NUM_LAYERS - 1)]
        failure = last_block.feed_forward.routed_experts.register_forward_hook(
            mock.Mock(side_effect=[None, RuntimeError("controlled forward failure")])
        )
        with self.assertRaisesRegex(RuntimeError, "controlled forward failure"):
            failing.train_step(seed=self.rank)
        failure.remove()
        self.assertEqual(failing.expert_groups_state(), expected_state)

        failing.model.reset_iter_state()
        for step in range(2):
            seed = 10 * step + self.rank
            self.assertTrue(
                torch.equal(
                    failing.train_step(seed=seed), expected.train_step(seed=seed)
                )
            )
        self._assert_same_parameters(failing, expected)
