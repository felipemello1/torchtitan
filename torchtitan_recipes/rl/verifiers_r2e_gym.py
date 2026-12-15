# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MLPerf Training v6.1 `qwen35_397b_grpo` RL recipes for TitanRL.

Provides small-to-medium Qwen3.5 recipes (`4B`, `9B`, `35B-A3B`) running the
MLPerf R2E-Gym splits (700 train / 251 val tasks, fixed order), the 5-tool
OpenHands CodeActAgent harness, leave-one-out GRPO, overlong filtering, and
grouped `pass@4` validation.
"""

from __future__ import annotations

import math

import verifiers.v1 as vf
from renderers import Qwen35RendererConfig
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import (
    Adam,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.renderer import from_renderers
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    BlockRematOverride,
    FullActivationRematConfig,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.examples.verifiers.data import VerifiersTaskDataset
from torchtitan.rl.examples.verifiers.generation_server import GenerationServer
from torchtitan.rl.examples.verifiers.r2e_gym.harness import (
    OpenHandsCodeActHarnessConfig,
    register_harness_alias,
)
from torchtitan.rl.examples.verifiers.r2e_gym.taskset import (
    R2EGymTaskConfig,
    R2EGymTasksetConfig,
)
from torchtitan.rl.examples.verifiers.rollouter import (
    RewardFromVerifiers,
    VerifiersRolloutWorker,
)
from torchtitan.rl.examples.verifiers.worker_setup import register_local_taskset_alias
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.generator.vllm.config import VLLMCudaGraphConfig
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan.rl.generator.vllm.session_kv_holder import VLLMSessionKVHolder
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.data import IterableRolloutDataLoader
from torchtitan.rl.rollout.recorder import (
    KeepExtremeRewardsFilter,
    RolloutSampleRecorder,
)
from torchtitan.rl.rollout.rollouter import Rollouter
from torchtitan.rl.rollout.rubric import Rubric
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.routing.strategies import (
    LeastLoadedRoutingStrategy,
    StickySessionRoutingStrategy,
)
from torchtitan.rl.trainer.losses import DAPOLoss
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder
from verifiers.v1.configs.agent import TimeoutConfig as AgentTimeoutConfig

from torchtitan_recipes.rl.model_configs import build_rl_model_configs

DEFAULT_TRAIN_JSONL = "./assets/mlperf_r2e_gym/benchmark_r2e_gym_easy_train.jsonl"
DEFAULT_VAL_JSONL = "./assets/mlperf_r2e_gym/benchmark_r2e_gym_easy_val.jsonl"


def _mlperf_lr_and_clip(global_batch_size: int) -> tuple[float, float]:
    """MLPerf `qwen35_397b_grpo` GBS scaling rules for LR and max grad norm.

    From `mlcommons/training_policies` (`training_rules.adoc:460-476`):
    `lr = 1e-6 * sqrt(GBS / 256)` and `grad_clip = 0.125 * sqrt(256 / GBS)`.
    """
    scale = math.sqrt(global_batch_size / 256.0)
    return 1e-6 * scale, 0.125 / scale


def _mlperf_r2e_rollouter_config(
    *,
    max_context_length: int = 65536,
) -> Rollouter.Config:
    """Build the MLPerf R2E-Gym + OpenHands CodeActAgent rollouter config."""
    taskset_id = register_local_taskset_alias(R2EGymTasksetConfig.__module__)
    harness_id = register_harness_alias()
    task_cfg = R2EGymTaskConfig(test_timeout=60)

    training_taskset = R2EGymTasksetConfig(
        id=taskset_id,
        jsonl_path=DEFAULT_TRAIN_JSONL,
        task=task_cfg,
    )
    validation_taskset = R2EGymTasksetConfig(
        id=taskset_id,
        jsonl_path=DEFAULT_VAL_JSONL,
        task=task_cfg,
    )

    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=VerifiersTaskDataset.Config(
                verifiers_taskset=training_taskset, seed=42, shuffle=False
            ),
        ),
        validation_dataset=VerifiersTaskDataset.Config(
            verifiers_taskset=validation_taskset, seed=42, shuffle=False
        ),
        worker=VerifiersRolloutWorker.Config(
            rubric=Rubric.Config(
                reward_fns=[RewardFromVerifiers.Config(weight=1.0)],
            ),
            advantage=AdvantageEstimator.Config(
                should_std_normalize=True,
                use_leave_one_out_baseline=True,
            ),
            environment=vf.SingleAgentEnvConfig(
                taskset=training_taskset,
                agent=vf.AgentConfig(
                    harness=OpenHandsCodeActHarnessConfig(
                        id=harness_id,
                        command_timeout=60,
                    ),
                    runtime=vf.DockerConfig(),
                    max_turns=30,
                    timeout=AgentTimeoutConfig(
                        setup=600,
                        rollout=1800,
                        scoring=300,
                    ),
                ),
            ),
            generation_server=GenerationServer.Config(
                max_rollout_tokens=max_context_length
            ),
        ),
    )


def _build_mlperf_config(
    *,
    model_flavor: str,
    hf_assets_path: str,
    dump_folder: str,
    num_training_steps: int,
    num_prompts: int,
    num_samples: int,
    num_generators: int,
    trainer_parallelism: ParallelismConfig,
    generator_parallelism: InferenceParallelismConfig,
    validation: ValidationConfig,
    use_dist_moe: bool = False,
    trainer_dist_moe_transform: DistMoeTransform | None = None,
    generator_dist_moe_transform: DistMoeTransform | None = None,
    trainer_dist_moe_runtime: DistMoeRuntime.Config | None = None,
    generator_dist_moe_runtime: DistMoeRuntime.Config | None = None,
    activation_remat: ActivationRematConfig | None = None,
    moment_cpu_offload_fraction: float = 0.0,
    loss_num_chunks: int | None = None,
    gpu_memory_limit: float = 0.8,
    reset_kv_cache_on_model_state_dict_load: bool = True,
    target_offpolicy_steps: int = 1,
    windowed_fifo_batches: int | None = None,
    generator_load_checkpoint: bool = True,
    cuda_graph_capture_sizes: list[int] | None = None,
    kv_cache_dtype: str = "auto",
    session_kv_holder: VLLMSessionKVHolder.Config | None = None,
) -> Controller.Config:
    """Shared MLPerf R2E-Gym Qwen3.5 GRPO controller config builder."""
    max_context_length = 65536
    max_num_batched_tokens = 16384
    lr, max_norm = _mlperf_lr_and_clip(num_prompts * num_samples)

    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        model_flavor,
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
        seq_len=max_context_length,
        attn_backend="varlen",
    )

    config = Controller.Config(
        hf_assets_path=hf_assets_path,
        dump_folder=dump_folder,
        async_loop=AsyncLoopConfig(
            num_training_steps=num_training_steps,
            num_prompts_per_train_step=num_prompts,
            num_samples_per_prompt=num_samples,
            target_offpolicy_steps=target_offpolicy_steps,
            windowed_fifo_batches=windowed_fifo_batches,
            validation=validation,
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                    drop_overlong_rollouts=True,
                )
            ),
        ),
        rollouter=_mlperf_r2e_rollouter_config(max_context_length=max_context_length),
        renderer=from_renderers(Qwen35RendererConfig(enable_thinking=False)),
        num_generators=num_generators,
        generator_router=InterGeneratorRouter.Config(
            strategy=StickySessionRoutingStrategy.Config(
                fallback_strategy=LeastLoadedRoutingStrategy.Config()
            )
        ),
        rollout_recorder=RolloutSampleRecorder.Config(
            filter=KeepExtremeRewardsFilter.Config(k=1, keep_errors=True)
        ),
        metrics=MetricsProcessor.Config(
            console_log_keys_validation=[
                "validation_reward/_mean",
                "validation_reward/best_of_4/mean",
                "validation/response_length/mean",
            ]
        ),
        precision=PrecisionConfig(
            dtype="float32", param_dtype="bfloat16", reduce_dtype="bfloat16"
        ),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[
                        Adam.Config(
                            pattern=r".*",
                            lr=lr,
                            betas=(0.9, 0.999),
                            eps=1e-8,
                            weight_decay=0.0,
                            moment_cpu_offload_fraction=moment_cpu_offload_fraction,
                        )
                    ]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=0, min_lr_factor=1.0
                ),
                max_norm=max_norm,
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=max_context_length,
            ),
            parallelism=trainer_parallelism,
            dist_moe_runtime=(
                trainer_dist_moe_runtime
                or DistMoeRuntime.Config(scratch_capacity_factor=4.0)
                if use_dist_moe
                else None
            ),
            activation_remat=activation_remat or FullActivationRematConfig(),
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True, load_only=True
            ),
            # TODO: add exact MLPerf seq-mask-tis ([0.999, 1.002]) once
            # ChunkedLossWrapper receives per-sequence boundaries.
            loss=ChunkedLossWrapper.Config(
                num_chunks=loss_num_chunks or (max_context_length // 2048),
                loss_fn=DAPOLoss.Config(
                    ratio_clip_low=0.2,
                    ratio_clip_high=0.28,
                    global_vocab_size=decoder_vocab_size(trainer_model),
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            engine=VLLMEngine.Config(
                cuda_graph=VLLMCudaGraphConfig(
                    mode="FULL", capture_sizes=cuda_graph_capture_sizes
                ),
                kv_cache_dtype=kv_cache_dtype,
                session_kv_holder=session_kv_holder,
            ),
            parallelism=generator_parallelism,
            dist_moe_runtime=(
                generator_dist_moe_runtime
                or DistMoeRuntime.Config(scratch_capacity_factor=4.0, inference=True)
                if use_dist_moe
                else None
            ),
            checkpointer=(
                CheckpointManager.Config(initial_load_in_hf=True)
                if generator_load_checkpoint
                else None
            ),
            gpu_memory_limit=gpu_memory_limit,
            max_num_batched_tokens=max_num_batched_tokens,
            reset_kv_cache_on_model_state_dict_load=(
                reset_kv_cache_on_model_state_dict_load
            ),
            sampling=SamplingConfig(
                temperature=1.0, top_p=1.0, max_tokens=max_context_length
            ),
        ),
    )
    if use_dist_moe:
        config.trainer = apply_transforms(
            config.trainer, [trainer_dist_moe_transform or DistMoeTransform()]
        )
        config.generator = apply_transforms(
            config.generator, [generator_dist_moe_transform or DistMoeTransform()]
        )
    return config


def rl_grpo_qwen3_5_4b_mlperf() -> Controller.Config:
    """Qwen3.5-4B MLPerf R2E-Gym recipe on 4 GPUs (1 trainer + 3 generators)."""
    return _build_mlperf_config(
        model_flavor="4B",
        hf_assets_path="./assets/hf/Qwen3.5-4B",
        dump_folder="outputs/rl/qwen3_5_4b_mlperf",
        num_training_steps=20,
        num_prompts=8,
        num_samples=8,
        num_generators=3,
        trainer_parallelism=ParallelismConfig(data_parallel_shard_degree=1),
        generator_parallelism=InferenceParallelismConfig(
            data_parallel_degree=1, tensor_parallel_degree=1
        ),
        validation=ValidationConfig(
            steps=16,
            freq=10,
            num_samples_per_prompt=4,
            temperature=0.1,
            top_p=0.95,
            validate_at_step_0=False,
        ),
    )


def rl_grpo_qwen3_5_9b_mlperf() -> Controller.Config:
    """Qwen3.5-9B MLPerf R2E-Gym recipe on 16 GPUs (4 trainer + 12 generators)."""
    return _build_mlperf_config(
        model_flavor="9B",
        hf_assets_path="./assets/hf/Qwen3.5-9B",
        dump_folder="outputs/rl/qwen3_5_9b_mlperf",
        num_training_steps=20,
        num_prompts=8,
        num_samples=16,
        num_generators=12,
        trainer_parallelism=ParallelismConfig(data_parallel_shard_degree=4),
        generator_parallelism=InferenceParallelismConfig(
            data_parallel_degree=1, tensor_parallel_degree=1
        ),
        validation=ValidationConfig(
            steps=251,
            freq=10,
            num_samples_per_prompt=4,
            temperature=0.1,
            top_p=0.95,
            validate_at_step_0=True,
            validate_after_training=True,
        ),
    )


def rl_grpo_qwen3_5_35b_a3b_mlperf() -> Controller.Config:
    """Qwen3.5-35B-A3B MoE MLPerf R2E-Gym recipe on 8 hosts x 4 GPUs (4T + 28G)."""
    return _build_mlperf_config(
        model_flavor="35B-A3B",
        hf_assets_path="./assets/hf/Qwen3.5-35B-A3B",
        dump_folder="outputs/rl/qwen3_5_35b_a3b_mlperf",
        num_training_steps=30,
        num_prompts=16,
        num_samples=16,
        num_generators=7,
        trainer_parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            tensor_parallel_degree=2,
            expert_parallel_degree=4,
        ),
        generator_parallelism=InferenceParallelismConfig(
            data_parallel_degree=4,
            tensor_parallel_degree=1,
            expert_parallel_degree=4,
        ),
        validation=ValidationConfig(
            steps=251,
            freq=10,
            num_samples_per_prompt=4,
            temperature=0.1,
            top_p=0.95,
            validate_at_step_0=False,
        ),
        use_dist_moe=True,
    )


_MLPERF_397B_CUDAGRAPH_SIZES = [
    1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096, 8192, 16384,
]


def rl_grpo_qwen3_5_397b_a17b_mlperf(
    *,
    hf_assets_path: str = "./assets/hf/Qwen3.5-397B-A17B",
    num_generators: int = 4,
    trainer_expert_parallel_degree: int = 16,
    generator_dist_moe_transform: DistMoeTransform | None = None,
    trainer_dist_moe_transform: DistMoeTransform | None = None,
    num_training_steps: int = 11,
    target_offpolicy_steps: int = 2,
    windowed_fifo_batches: int | None = 2,
    val_steps: int = 251,
    kv_cache_dtype: str = "auto",
    cuda_graph_capture_sizes: list[int] | None = None,
    session_kv_holder: VLLMSessionKVHolder.Config | None = None,
    enable_session_kv_holder: bool = True,
) -> Controller.Config:
    """Official MLPerf v6.1 Qwen3.5-397B-A17B R2E-Gym recipe on 64 GPUs (32T + 32G).

    Requires each Dist-MoE EP group (trainer EP=16, generator EP=8) to sit inside
    one NVLink scale-up domain, and host env
    ``PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:1``
    for 100% CPU-offloaded Adam moments.
    """
    import dist_moe

    full_attn_blocks = [f"layers.{i}" for i in range(3, 60, 4)]
    gen_moe = generator_dist_moe_transform or DistMoeTransform(
        expert_precision="mxfp8",
        block_scaled_config=dist_moe.BlockScaledConfig(
            pipeline="mega", fast_math=True
        ),
        mxfp8_mega_fused_inference=True,
    )
    trn_moe = trainer_dist_moe_transform or DistMoeTransform(
        inplace_wgrad_accum=True,
    )
    return _build_mlperf_config(
        model_flavor="397B-A17B",
        hf_assets_path=hf_assets_path,
        dump_folder="outputs/rl/qwen3_5_397b_a17b_mlperf",
        num_training_steps=num_training_steps,
        num_prompts=32,
        num_samples=16,
        num_generators=num_generators,
        trainer_parallelism=ParallelismConfig(
            data_parallel_shard_degree=16,
            tensor_parallel_degree=2,
            enable_sequence_parallel=True,
            expert_parallel_degree=trainer_expert_parallel_degree,
        ),
        generator_parallelism=InferenceParallelismConfig(
            data_parallel_degree=8,
            tensor_parallel_degree=1,
            expert_parallel_degree=8,
        ),
        validation=ValidationConfig(
            steps=val_steps,
            freq=10,
            num_samples_per_prompt=4,
            temperature=0.1,
            top_p=0.95,
            validate_at_step_0=False,
            validate_after_training=val_steps > 0,
        ),
        use_dist_moe=True,
        trainer_dist_moe_transform=trn_moe,
        generator_dist_moe_transform=gen_moe,
        trainer_dist_moe_runtime=DistMoeRuntime.Config(
            scratch_capacity_factor=4.0,
            vmm_capacity_factor=8.0,
        ),
        generator_dist_moe_runtime=DistMoeRuntime.Config(
            scratch_capacity_factor=8.0,
            inference=True,
        ),
        activation_remat=ActivationRematConfig(
            save_regions=[],
            block_overrides=[
                BlockRematOverride(
                    blocks=full_attn_blocks,
                    save_regions=["*inner_attention"],
                )
            ],
        ),
        moment_cpu_offload_fraction=1.0,
        loss_num_chunks=16,
        gpu_memory_limit=0.85,
        reset_kv_cache_on_model_state_dict_load=False,
        target_offpolicy_steps=target_offpolicy_steps,
        windowed_fifo_batches=windowed_fifo_batches,
        generator_load_checkpoint=False,
        cuda_graph_capture_sizes=(
            cuda_graph_capture_sizes or list(_MLPERF_397B_CUDAGRAPH_SIZES)
        ),
        kv_cache_dtype=kv_cache_dtype,
        session_kv_holder=(
            session_kv_holder
            if session_kv_holder is not None
            else (VLLMSessionKVHolder.Config() if enable_session_kv_holder else None)
        ),
    )
