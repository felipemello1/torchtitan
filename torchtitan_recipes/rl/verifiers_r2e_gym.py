# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MLPerf Training v6.1 `qwen35_397b_grpo` RL recipes for TitanRL.

Provides Qwen3.5 recipes (`4B`, `9B`, `35B-A3B`, `397B-A17B`) running the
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

    Matches `mlcommons/training_results_v6.1` (`d5458b9f8c3c`, `config_GBS512.sh:7-8`):
    `lr = round(sqrt(GBS / 256), 10) * 1e-6` (`1.4142135624e-06` at GBS 512) and
    `grad_clip = round(0.125 / sqrt(GBS / 256), 11)` (`0.08838834765` at GBS 512).
    """
    scale = math.sqrt(global_batch_size / 256.0)
    return round(scale, 10) * 1e-6, round(0.125 / scale, 11)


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
    target_offpolicy_steps: int,
    windowed_fifo_batches: int | None,
    activation_remat: ActivationRematConfig,
    trainer_dist_moe: DistMoeTransform | None,
    trainer_dist_moe_runtime: DistMoeRuntime.Config | None,
    generator_dist_moe: DistMoeTransform | None,
    generator_dist_moe_runtime: DistMoeRuntime.Config | None,
    generator_checkpointer: CheckpointManager.Config | None,
    cuda_graph: VLLMCudaGraphConfig,
    reset_kv_cache_on_model_state_dict_load: bool,
    moment_cpu_offload_fraction: float,
    loss_num_chunks: int,
    generator_gpu_memory_limit: float,
    max_num_batched_tokens: int = 16384,
    session_kv_holder: VLLMSessionKVHolder.Config | None = None,
) -> Controller.Config:
    """Shared MLPerf R2E-Gym Qwen3.5 GRPO controller config builder."""
    if (trainer_dist_moe is None) != (trainer_dist_moe_runtime is None):
        raise ValueError(
            "trainer_dist_moe and trainer_dist_moe_runtime must both be set or both be None."
        )
    if (generator_dist_moe is None) != (generator_dist_moe_runtime is None):
        raise ValueError(
            "generator_dist_moe and generator_dist_moe_runtime must both be set or both be None."
        )
    max_context_length = 65536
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
            dist_moe_runtime=trainer_dist_moe_runtime,
            activation_remat=activation_remat,
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True, load_only=True
            ),
            # TODO: add exact MLPerf seq-mask-tis ([0.999, 1.002]) once
            # ChunkedLossWrapper receives per-sequence boundaries.
            loss=ChunkedLossWrapper.Config(
                num_chunks=loss_num_chunks,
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
                cuda_graph=cuda_graph,
                session_kv_holder=session_kv_holder,
            ),
            parallelism=generator_parallelism,
            dist_moe_runtime=generator_dist_moe_runtime,
            checkpointer=generator_checkpointer,
            gpu_memory_limit=generator_gpu_memory_limit,
            max_num_batched_tokens=max_num_batched_tokens,
            reset_kv_cache_on_model_state_dict_load=(
                reset_kv_cache_on_model_state_dict_load
            ),
            sampling=SamplingConfig(
                temperature=1.0, top_p=1.0, max_tokens=max_context_length
            ),
        ),
    )
    if trainer_dist_moe is not None:
        config.trainer = apply_transforms(config.trainer, [trainer_dist_moe])
    if generator_dist_moe is not None:
        config.generator = apply_transforms(config.generator, [generator_dist_moe])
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
        target_offpolicy_steps=1,
        windowed_fifo_batches=None,
        activation_remat=FullActivationRematConfig(),
        trainer_dist_moe=None,
        trainer_dist_moe_runtime=None,
        generator_dist_moe=None,
        generator_dist_moe_runtime=None,
        generator_checkpointer=CheckpointManager.Config(initial_load_in_hf=True),
        cuda_graph=VLLMCudaGraphConfig(mode="FULL"),
        reset_kv_cache_on_model_state_dict_load=True,
        moment_cpu_offload_fraction=0.0,
        loss_num_chunks=32,
        generator_gpu_memory_limit=0.8,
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
        target_offpolicy_steps=1,
        windowed_fifo_batches=None,
        activation_remat=FullActivationRematConfig(),
        trainer_dist_moe=None,
        trainer_dist_moe_runtime=None,
        generator_dist_moe=None,
        generator_dist_moe_runtime=None,
        generator_checkpointer=CheckpointManager.Config(initial_load_in_hf=True),
        cuda_graph=VLLMCudaGraphConfig(mode="FULL"),
        reset_kv_cache_on_model_state_dict_load=True,
        moment_cpu_offload_fraction=0.0,
        loss_num_chunks=32,
        generator_gpu_memory_limit=0.8,
    )


def rl_grpo_qwen3_5_35b_a3b_mlperf() -> Controller.Config:
    """Qwen3.5-35B-A3B MoE MLPerf R2E-Gym recipe on 8 hosts x 4 GPUs.

    trainer      8 GPUs, BF16, FSDP 8 x TP 1 x EP 4 (each EP group fits one 4-GPU host)
    generators   6 engines x 4 GPUs, DP 4 x TP 1 x EP 4, MXFP8 Dist-MoE Mega fused inference
    remat        the 10 full-attention blocks (layers 3, 7, ..., 39) save `inner_attention`;
                 the 30 GDN blocks recompute everything
    off-policy   64 rollout groups in flight (up to 1,024 training sandboxes, ~2,000 during
                 validation); a batch is at most 4 policy versions old
    """
    from dist_moe import BlockScaledConfig

    return _build_mlperf_config(
        model_flavor="35B-A3B",
        hf_assets_path="./assets/hf/Qwen3.5-35B-A3B",
        dump_folder="outputs/rl/qwen3_5_35b_a3b_mlperf",
        num_training_steps=30,
        num_prompts=16,
        num_samples=16,
        num_generators=6,
        trainer_parallelism=ParallelismConfig(
            data_parallel_shard_degree=8,
            tensor_parallel_degree=1,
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
            validate_after_training=True,
        ),
        target_offpolicy_steps=3,
        windowed_fifo_batches=1,
        activation_remat=ActivationRematConfig(
            save_regions=[],
            block_overrides=[
                BlockRematOverride(
                    # Full-attention blocks are every 4th layer ((layer_id + 1) % 4 == 0).
                    blocks=[f"layers.{i}" for i in range(3, 40, 4)],
                    save_regions=["*inner_attention"],
                )
            ],
        ),
        trainer_dist_moe=DistMoeTransform(),
        trainer_dist_moe_runtime=DistMoeRuntime.Config(scratch_capacity_factor=4.0),
        generator_dist_moe=DistMoeTransform(
            expert_precision="mxfp8",
            block_scaled_config=BlockScaledConfig(pipeline="mega"),
            mxfp8_mega_fused_inference=True,
        ),
        generator_dist_moe_runtime=DistMoeRuntime.Config(
            scratch_capacity_factor=4.0, inference=True
        ),
        generator_checkpointer=CheckpointManager.Config(initial_load_in_hf=True),
        cuda_graph=VLLMCudaGraphConfig(mode="FULL"),
        reset_kv_cache_on_model_state_dict_load=True,
        moment_cpu_offload_fraction=0.0,
        loss_num_chunks=32,
        generator_gpu_memory_limit=0.85,
    )


# The default capture list would be 154 FULL graphs for this recipe (103 mixed + 51 decode);
# these 20 sizes cover up to max_num_batched_tokens=32768 (34 graphs: 20 mixed + 14 decode).
_MLPERF_397B_CUDAGRAPH_SIZES = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
)


def rl_grpo_qwen3_5_397b_a17b_mlperf() -> Controller.Config:
    """MLPerf v6.1 `qwen35_397b_grpo` recipe for 64 GPUs.

    trainer      32 GPUs, BF16, FSDP 16 x TP 2 x EP 16, sequence parallel; FP32 Adam moments on host
    generators   4 engines x 8 GPUs, DP 8 x TP 1 x EP 8, MXFP8 Mega Dist-MoE (approximate SwiGLU
                 sigmoid), session KV holder on, max_num_batched_tokens=32768; first weights arrive by sync
    remat        the 15 full-attention blocks (layers 3, 7, ..., 59) save `inner_attention`;
                 the 45 GDN blocks recompute everything
    off-policy   160 rollout groups in flight (2,560 sandboxes); no cap on a batch's policy age

    Needs: one NVLink domain per EP group; ~260 GiB of GPU memory per trainer GPU; pinned host memory of
    ~160 GB per trainer GPU and ~100 GB per generator GPU; and
    `PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:1`.
    Each unit of `vmm_capacity_factor` above `scratch_capacity_factor` pins ~8.7 GB of host memory
    per trainer GPU. See `torchtitan/rl/examples/verifiers/r2e_gym/README.md` for differences from the
    MLPerf reference.
    """
    from dist_moe import BlockScaledConfig

    return _build_mlperf_config(
        model_flavor="397B-A17B",
        hf_assets_path="./assets/hf/Qwen3.5-397B-A17B",
        dump_folder="outputs/rl/qwen3_5_397b_a17b_mlperf",
        num_training_steps=11,
        num_prompts=32,
        num_samples=16,
        num_generators=4,
        trainer_parallelism=ParallelismConfig(
            data_parallel_shard_degree=16,
            tensor_parallel_degree=2,
            enable_sequence_parallel=True,
            expert_parallel_degree=16,
        ),
        generator_parallelism=InferenceParallelismConfig(
            data_parallel_degree=8,
            tensor_parallel_degree=1,
            expert_parallel_degree=8,
        ),
        validation=ValidationConfig(
            steps=251,
            freq=None,
            num_samples_per_prompt=4,
            temperature=0.1,
            top_p=0.95,
            validate_at_step_0=False,
            validate_after_training=True,
        ),
        target_offpolicy_steps=4,
        windowed_fifo_batches=None,
        activation_remat=ActivationRematConfig(
            save_regions=[],
            block_overrides=[
                BlockRematOverride(
                    # Full-attention blocks are every 4th layer ((layer_id + 1) % 4 == 0).
                    blocks=[f"layers.{i}" for i in range(3, 60, 4)],
                    save_regions=["*inner_attention"],
                )
            ],
        ),
        trainer_dist_moe=DistMoeTransform(),
        trainer_dist_moe_runtime=DistMoeRuntime.Config(
            scratch_capacity_factor=4.0,
            vmm_capacity_factor=8.0,
        ),
        generator_dist_moe=DistMoeTransform(
            expert_precision="mxfp8",
            block_scaled_config=BlockScaledConfig(pipeline="mega", fast_math=True),
            mxfp8_mega_fused_inference=True,
        ),
        generator_dist_moe_runtime=DistMoeRuntime.Config(
            scratch_capacity_factor=8.0,
            inference=True,
        ),
        generator_checkpointer=None,
        cuda_graph=VLLMCudaGraphConfig(
            mode="FULL", capture_sizes=list(_MLPERF_397B_CUDAGRAPH_SIZES)
        ),
        reset_kv_cache_on_model_state_dict_load=False,
        moment_cpu_offload_fraction=1.0,
        max_num_batched_tokens=32768,
        session_kv_holder=VLLMSessionKVHolder.Config(),
        loss_num_chunks=16,
        generator_gpu_memory_limit=0.85,
    )
