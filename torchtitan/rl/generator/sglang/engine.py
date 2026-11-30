# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SGLang inference engine for the RL generator: every SGLang call the generator makes."""

from __future__ import annotations

import dataclasses
import gc
import glob
import json
import logging
import os
import time
from array import array
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.distributed as dist
import triton
from safetensors import safe_open
from sglang.srt.layers.sampler import SGLANG_RETURN_ORIGINAL_LOGPROB
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenIDOutput,
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.scheduler import (
    allocate_distinct_stream,
    is_war_barrier_enabled,
    Scheduler,
)
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.runtime_context import get_parallel, get_schedule, publish, SpawnRanks
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils.common import next_power_of_2

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.config import DebugConfig, PrecisionConfig
from torchtitan.models.common.attention import MLAAttention
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.attention.kda import KDA
from torchtitan.models.common.attention.linear_attention import LinearAttention
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.rl.generator.engine import (
    GenerationEngine,
    KVCacheCapacity,
    ModelStateDictLoadMode,
)
from torchtitan.rl.generator.model import validate_ep_token_dispatchers
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.sglang.attention.attention import (
    TORCHTITAN_VARLEN_ATTENTION_BACKEND,
)
from torchtitan.rl.generator.sglang.batch_invariance import (
    force_trainer_logprobs_for_batch_invariance,
)
from torchtitan.rl.generator.sglang.registry import (
    CONTEXT_LENGTH_MARGIN,
    register_to_sglang,
    TORCHTITAN_CONFIG_PARSER,
)
from torchtitan.rl.generator.types import (
    EngineRequest,
    FinishedRequest,
    RequestMetricsInputs,
    SamplingConfig,
)

logger = logging.getLogger(__name__)

# SGLang clamps a -inf logprob to its dtype's min (OutputLogprobProcessor.compute_logprobs):
# -3.4028e38 for float32 logits, -3.3895e38 for bfloat16. Both are at or below this floor.
# TODO: when the vLLM engine aborts non-finite logprobs too, move this floor and the
# "abort, no tokens" result into torchtitan/rl/generator/, shared by both engines.
_LOGPROB_FLOOR = torch.finfo(torch.bfloat16).min

# Seconds between `SGLangEngine.step`'s stats lines.
_STATS_LINE_INTERVAL_S = 10.0

# Dense checkpoint architectures SGLang's ModelConfig builds a Qwen3.5 MTP draft for
# (Qwen3_5ForCausalLMMTP) with speculative decoding on.
_MTP_DRAFT_ARCHITECTURES = frozenset(
    {"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"}
)

# ServerArgs fields that SGLangEngine sets itself or does not support, so
# extra_server_args cannot set them. Every key that names CUDA graphs is also
# reserved for the engine (see Config.__post_init__).
_TORCHTITAN_SERVER_ARGS = frozenset(
    {
        "model_path",
        "model_config_parser",
        "skip_tokenizer_init",
        "dtype",
        "mamba_track_interval",
        "tp_size",
        "attn_dp_size",
        "mem_fraction_static",
        "max_running_requests",
        "context_length",
        "attention_backend",
        "page_size",
        "enable_priority_scheduling",
        "schedule_low_priority_values_first",
        "enable_session_radix_cache",
        "disable_cuda_graph",
        "disable_prefill_cuda_graph",
        "cuda_graph_backend_prefill",
        "cuda_graph_config",
        "skip_server_warmup",
        "log_level",
        "chunked_prefill_size",
        "random_seed",
        "enable_deterministic_inference",
        "disable_custom_all_reduce",
        # SGLang's limit counts only the requests in its waiting queue, so it would
        # not count the requests the engine holds back (see
        # SGLangEngine._awaiting_prefill).
        "max_queued_requests",
        "enable_unified_memory",
        "kv_cache_dtype",
        "prefill_max_requests",
        # A config file sends a parse to SGLang's HF parser (TorchTitanConfigParser).
        "decrypted_config_file",
        "decrypted_draft_config_file",
        # Config.num_speculative_tokens sets these; extra_server_args cannot set any
        # other "speculative_*" key either.
        "speculative_algorithm",
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
        "speculative_use_rejection_sampling",
        "speculative_draft_attention_backend",
        "enable_linear_replayssm_spec",
        "disable_priority_preemption",
        "retraction_policy",
    }
)


class SGLangEngine(GenerationEngine):
    """The generator's SGLang scheduler, run in-process behind the calls the engine loop makes.

    Each rank builds its own SGLang ``Scheduler`` (no tokenizer, detokenizer or
    scheduler subprocesses) and steps it once per ``step()``; SGLang's TP schedulers make
    identical decisions, as the engine loop's SPMD contract requires. ``step()`` runs one
    iteration of SGLang's overlap event loop, so the CPU schedules the next batch while
    the GPU runs the current one, and returns the requests whose results that iteration
    processed.

    See ``GenerationEngine`` for the build arguments and the threading contract.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GenerationEngine.Config):
        cuda_graph: Literal["none", "decode", "breakable", "full"] = "full"
        """CUDA graphs SGLang captures. SGLang runs decode and prefill in separate
        batches (a mixed batch, with SGLang's enable_mixed_chunk, runs as a prefill
        batch) and captures each kind with its own graphs:

        - ``"none"``: everything runs eagerly.
        - ``"decode"``: full graphs for decode batches; prefill runs eagerly. Starts
          faster.
        - ``"breakable"``: ``"decode"``, plus SGLang's breakable graphs for prefill
          batches, which run attention eagerly between graph segments, at a CPU cost
          per layer in every prefill step. Linear attention (GDN, KDA) models need
          this mode for prefill graphs, since ``"full"`` raises for them.
        - ``"full"`` (default): full graphs for decode and prefill batches, attention
          included, with a request slot per running request. Raises for linear
          attention models, whose full prefill graphs SGLang fails to capture.

        Without prefill graphs, prefill is bound by the eager model's CPU overhead.
        """

        kv_cache_dtype: Literal["auto", "fp8"] = "auto"
        """KV cache element type:

            "auto"   the model dtype (bf16); attention runs the trainer's kernel
            "fp8"    e4m3 with scale 1; the query is cast to e4m3 too, and attention
                     runs FA4's fp8 forward (SM100 family only)

        fp8 vs auto:

            KV cache full, or long unique contexts   fp8: 2x the KV tokens, decode reads half the
                                                     KV bytes; GDN / KDA states keep their size, so a
                                                     hybrid model fits fewer than 2x the sessions
            trainer-vs-generator logprob gap         fp8: ~2.3x auto's mean abs diff, ~5.6x the
                                                     per-token KL estimate (k3)

        Ratios from Qwen3.5-0.8B at temperature 1, 1k-12k-token prompts. A run's
        step-1 `bit_wise/logprob_diff/mean` gives its own fp8 floor.
        """

        num_speculative_tokens: int = 0
        """Tokens the checkpoint's MTP head drafts per decode step; 0: off. The model
        verifies them with rejection sampling, so the output follows the model's
        distribution and the logprobs are the model's. Example: 3 emits 1 to 4 tokens
        per step. See the README (MTP speculative decoding) for memory, numerics and the
        setups that raise."""

        watermark: float = 0.1
        """The fraction of KV cache tokens that must stay free after admitting a new request
        while another runs, as vLLM's ``EngineArgs.watermark``. SGLang counts an idle
        session's cached KV as free, so the watermark limits running KV only. Admission
        counts against the pool minus it (``kv_cache_capacity``).

        Example, 10,000 tokens, 500 free, a new request needs 100 (400 free after):

            watermark=0.0    admitted
            watermark=0.03   admitted (400 >= 300)
            watermark=0.1    waits (400 < 1,000)
            no request running: admitted at any watermark

        SGLang reserves room for running requests' replies on top of it.
        """

        extra_server_args: dict[str, Any] = field(default_factory=dict)
        """Additional keyword arguments passed to SGLang's ``ServerArgs``, for options
        without a dedicated field (e.g. SGLang's hierarchical cache). Keys that
        TorchTitan sets itself, CUDA-graph and speculative keys included, raise a
        ``ValueError``."""

        def __post_init__(self) -> None:
            # cuda_graph owns SGLang's CUDA-graph settings: SGLang applies its
            # per-phase graph keys (e.g. cuda_graph_backend_decode) over
            # disable_cuda_graph, so one would capture graphs that the engine's
            # checks of cuda_graph assume are off. SGLang's prefill capture sizes and
            # the decode graphs, which stop at max_num_seqs (a DP rank's decode
            # tokens per step), stay within the step budget that Dist-MoE's buffers
            # and the DeepEP / HybridEP capacity check assume.
            owned_keys = sorted(
                key
                for key in self.extra_server_args
                if key in _TORCHTITAN_SERVER_ARGS
                or "cuda_graph" in key
                or key.startswith("speculative_")
            )
            if owned_keys:
                raise ValueError(
                    "extra_server_args cannot set ServerArgs that TorchTitan controls: "
                    f"{owned_keys}"
                )
            if not 0.0 <= self.watermark < 1.0:
                raise ValueError(f"watermark must be in [0, 1), got {self.watermark}")
            max_speculative_tokens = CONTEXT_LENGTH_MARGIN - 1
            if not 0 <= self.num_speculative_tokens <= max_speculative_tokens:
                # A verify step reads keys up to k tokens past a request's tokens, and
                # SGLang's context is CONTEXT_LENGTH_MARGIN tokens above the model's.
                raise ValueError(
                    f"num_speculative_tokens must be in [0, {max_speculative_tokens}], "
                    f"got {self.num_speculative_tokens}"
                )
            if self.num_speculative_tokens > 0 and self.extra_server_args.get(
                "enable_mixed_chunk"
            ):
                # A mixed step decodes each running request as a 1-token prefill row
                # on its state slot, which ReplaySSM verify leaves behind the request
                # by up to a ring of accepted tokens.
                raise ValueError(
                    "enable_mixed_chunk would decode running requests from stale GDN "
                    "states with num_speculative_tokens > 0: drop it"
                )
            # A HiCache storage backend (L3) outlives a run and a new run's policy
            # versions (the cache salts) restart at 0, so a run could read KV that
            # another run's weights computed. Only Mooncake has a verified key
            # prefix that scopes keys to a run (extra_backend_tag).
            storage_backend = self.extra_server_args.get("hicache_storage_backend")
            if storage_backend not in (None, "mooncake"):
                raise ValueError(
                    "TorchTitan allows only the 'mooncake' HiCache storage backend "
                    f"(SGLang supports more), got {storage_backend!r}: only Mooncake "
                    "has a verified key prefix that scopes keys to a run "
                    "(extra_backend_tag), and without one a run could read KV that "
                    "another run's weights computed"
                )
            if storage_backend == "mooncake":
                extra_config = json.loads(
                    self.extra_server_args.get("hicache_storage_backend_extra_config")
                    or "{}"
                )
                if not extra_config.get("extra_backend_tag"):
                    raise ValueError(
                        "The Mooncake HiCache storage backend needs an "
                        "'extra_backend_tag' (the Store key prefix that scopes keys "
                        "to a run) in hicache_storage_backend_extra_config (a JSON "
                        "string)"
                    )
                if "master_server_address" in extra_config:
                    raise ValueError(
                        "Remove master_server_address from "
                        "hicache_storage_backend_extra_config: the controller starts "
                        "the job's Mooncake master on its host and sets this address "
                        "for every generator (got "
                        f"{extra_config['master_server_address']!r})"
                    )

        @property
        def uses_mooncake_store(self) -> bool:
            return self.extra_server_args.get("hicache_storage_backend") == "mooncake"

    def __init__(
        self,
        config: Config,
        *,
        model: Decoder.Config,
        parallelism: InferenceParallelismConfig,
        model_path: str,
        max_num_seqs: int,
        precision: PrecisionConfig,
        gpu_memory_limit: float,
        max_num_batched_tokens: int | None,
        max_num_topk_logprobs: int,
        checkpointer: CheckpointManager.Config | None,
        dist_moe_runtime: DistMoeRuntime.Config | None,
        debug: DebugConfig,
        reset_kv_cache_on_model_state_dict_load: bool,
        model_state_dict_load_mode: ModelStateDictLoadMode,
        vision_processor: VisionProcessor.Config | None,
        mooncake_master_address: str | None,
        rank: int,
        generator_name: str,
        output_dir: str,
    ):
        # SGLang takes any top_logprobs_num per request: no engine-wide bound to set.
        del output_dir, max_num_topk_logprobs
        if vision_processor is not None:
            raise ValueError(
                "SGLangEngine serves text prompts only; image prompts "
                "(Controller.Config.vision_processor) need VLLMEngine."
            )
        if parallelism.enable_sequence_parallel:
            raise ValueError("SGLangEngine does not support sequence parallelism")
        if config.kv_cache_dtype == "fp8":
            if debug.batch_invariant:
                raise ValueError(
                    "debug.batch_invariant needs kv_cache_dtype='auto', got 'fp8': fp8 "
                    "attention runs FA4's fp8 forward, which the trainer does not run, so "
                    "generator logprobs can't match the trainer's bitwise"
                )
            # Setups no fp8 run has covered.
            untested = []
            if parallelism.tensor_parallel_degree > 1:
                untested.append(
                    f"tensor_parallel_degree={parallelism.tensor_parallel_degree}"
                )

            if parallelism.data_parallel_degree > 1:
                untested.append(
                    f"data_parallel_degree={parallelism.data_parallel_degree}"
                )

            windowed_layers = [
                (layer_id, layer.attention.sliding_window_size)
                for layer_id, layer in enumerate(model.layers)
                if getattr(layer.attention, "sliding_window_size", None) is not None
            ]
            if windowed_layers:
                untested.append(
                    f"sliding-window layers, (layer, window) {windowed_layers[:2]}"
                )

            mla_layers = [
                layer_id
                for layer_id, layer in enumerate(model.layers)
                if isinstance(
                    getattr(layer.attention, "inner_attention", None),
                    MLAAttention.Config,
                )
            ]
            if mla_layers:
                untested.append(f"MLA layers {mla_layers[:2]}")

            if config.uses_mooncake_store:
                untested.append("the Mooncake HiCache storage backend")

            if untested:
                raise ValueError(
                    f"kv_cache_dtype='fp8' is untested with {'; '.join(untested)}; "
                    "set kv_cache_dtype='auto'"
                )
        if SGLANG_RETURN_ORIGINAL_LOGPROB:
            raise ValueError(
                "SGLANG_RETURN_ORIGINAL_LOGPROB makes SGLang return logprobs before "
                "temperature, but the trainer's importance ratio needs the logprobs of the "
                "distribution SGLang samples from: unset it."
            )
        # Reset mode clears KV at each weight load instead of salting requests by
        # policy version, but SGLang's KV reset (flush_cache) clears GPU and host
        # memory, not the storage backend: unsalted requests would read KV that
        # earlier weights computed.
        # TODO(https://github.com/pytorch/torchtitan/pull/5953): drop with the
        # reset mode.
        if (
            config.extra_server_args.get("hicache_storage_backend") is not None
            and reset_kv_cache_on_model_state_dict_load
        ):
            raise ValueError(
                "A HiCache storage backend requires "
                "reset_kv_cache_on_model_state_dict_load=False: SGLang's KV reset "
                "does not clear the storage backend"
            )
        if config.extra_server_args.get("enable_hierarchical_cache") and any(
            isinstance(layer.attention, KDA.Config) for layer in model.layers
        ):
            # TODO(https://github.com/pytorch/torchtitan/issues/6015): with HiCache's
            # default write_through policy, one run in 18 of the KDA parity class
            # mismatched the trainer (max logprob delta 3.1e-2); not root-caused.
            raise ValueError(
                "SGLangEngine does not support SGLang's hierarchical cache "
                "(enable_hierarchical_cache) for KDA models yet"
            )
        has_linear_attention = any(
            isinstance(layer.attention, LinearAttention.Config)
            for layer in model.layers
        )
        if has_linear_attention and config.cuda_graph == "full":
            # TODO(https://github.com/sgl-project/sglang/issues/48593): SGLang's
            # hybrid linear attention backend fails to capture full prefill graphs.
            raise ValueError(
                "SGLang cannot capture full prefill CUDA graphs of linear attention "
                "(GDN, KDA) models: set SGLangEngine.Config.cuda_graph to 'breakable'"
            )
        validate_ep_token_dispatchers(
            model,
            parallelism=parallelism,
            cuda_graph=config.cuda_graph != "none",
            deterministic=debug.deterministic,
        )
        if config.num_speculative_tokens > 0:
            if debug.batch_invariant:
                # Batch-invariant mode patches the trainer's logprobs into SGLang's
                # sampler (force_trainer_logprobs_for_batch_invariance); verify steps
                # compute theirs in SGLang's compute_spec_logprobs.
                raise ValueError(
                    "num_speculative_tokens > 0 does not support debug.batch_invariant"
                )

            # Setups no MTP run has covered.
            untested = []
            if parallelism.tensor_parallel_degree > 1:
                untested.append(
                    f"tensor_parallel_degree={parallelism.tensor_parallel_degree}"
                )

            if parallelism.data_parallel_degree > 1:
                untested.append(
                    f"data_parallel_degree={parallelism.data_parallel_degree}"
                )

            if model.first_moe is not None:
                # Also: SGLangModelWrapper's max_num_tokens_per_step counts one decode
                # token per running request; a verify step runs k + 1.
                untested.append("MoE layers")

            if any(isinstance(layer.attention, KDA.Config) for layer in model.layers):
                untested.append("KDA layers (no verify path)")

            if not any(
                isinstance(layer.attention, GDN.Config) for layer in model.layers
            ):
                untested.append("a model without GDN layers")

            if untested:
                raise ValueError(
                    "num_speculative_tokens > 0 is untested with "
                    f"{'; '.join(untested)}; set num_speculative_tokens=0"
                )

            # SGLang builds the draft from the checkpoint's MTP head, as its Qwen3.5 MTP
            # model for these architectures (ModelConfig's draft remap).
            with open(os.path.join(model_path, "config.json")) as config_file:
                architecture = json.load(config_file)["architectures"][0]
            if architecture not in _MTP_DRAFT_ARCHITECTURES:
                raise ValueError(
                    "num_speculative_tokens > 0 is untested with a checkpoint of "
                    f"architecture {architecture!r}: SGLang builds its Qwen3.5 MTP draft "
                    f"for {sorted(_MTP_DRAFT_ARCHITECTURES)}; set num_speculative_tokens=0"
                )

            weight_names = set()
            for path in glob.glob(os.path.join(model_path, "*.safetensors")):
                with safe_open(path, framework="pt") as weights:
                    weight_names.update(weights.keys())
            if not any(name.startswith("mtp.") for name in weight_names):
                raise ValueError(
                    "num_speculative_tokens > 0 needs a checkpoint with an MTP head, "
                    f"but no *.safetensors file in {model_path} has an mtp.* weight"
                )

        self.config = config
        self._reset_kv_cache_on_model_state_dict_load = (
            reset_kv_cache_on_model_state_dict_load
        )
        # SGLang honors per-request seeds only in its deterministic mode, which
        # _build_server_args turns on with DebugConfig.seed.
        self._honors_request_seeds = debug.seed is not None
        self._max_context_length = model.max_context_length
        if not dist.is_initialized():
            # As vLLM's external_launcher: the actor framework launched this process
            # with the torch elastic env (RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR,
            # MASTER_PORT); SGLang then builds its groups over this world.
            torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
            dist.init_process_group(init_method="env://")
        self._dp_size = parallelism.data_parallel_degree
        world_size = self._dp_size * parallelism.tensor_parallel_degree
        if dist.get_world_size() != world_size:
            raise ValueError(
                f"SGLangEngine needs one process per DP and TP rank, got world size "
                f"{dist.get_world_size()} for data_parallel_degree {self._dp_size} "
                f"and tensor_parallel_degree {parallelism.tensor_parallel_degree}"
            )

        # TODO(https://github.com/sgl-project/sglang/issues/48460): importing SGLang
        # replaces triton.next_power_of_2 with a host-only function, process-wide,
        # which Triton kernels cannot call (e.g. Dist-MoE's routing kernels); make it
        # callable in kernels again.
        triton.next_power_of_2 = triton.constexpr_function(next_power_of_2)
        if debug.seed is not None:
            # TODO(https://github.com/sgl-project/sglang/issues/48474): SGLang's
            # deterministic mode (needed for seeded sampling, see _build_server_args)
            # also overrides aten matmuls and reductions with SGLang's batch-invariant
            # kernels, process-wide. Batch invariance is DebugConfig.batch_invariant's,
            # with the trainer's kernels; skip SGLang's.
            ModelRunner.maybe_enable_batch_invariant_mode = lambda self: None
        if debug.batch_invariant:
            force_trainer_logprobs_for_batch_invariance()
        register_to_sglang(
            model,
            parallelism=parallelism,
            precision=precision,
            checkpointer_config=checkpointer,
            dist_moe_runtime=dist_moe_runtime,
            model_state_dict_load_mode=model_state_dict_load_mode,
            hf_assets_path=model_path,
        )
        server_args = self._build_server_args(
            model,
            parallelism=parallelism,
            model_path=model_path,
            max_num_seqs=max_num_seqs,
            param_dtype=precision.param_dtype,
            gpu_memory_limit=gpu_memory_limit,
            max_num_batched_tokens=max_num_batched_tokens,
            debug=debug,
            mooncake_master_address=mooncake_master_address,
        )
        publish(
            server_args,
            role="scheduler",
            ranks=SpawnRanks(
                world_rank=rank,
                dp_rank=None,
                gpu_id=torch.accelerator.current_device_index(),
            ),
        )
        # SGLang's attention-DP rank, so the Generator's check of data_parallel_rank
        # verifies that this rank's request slice matches its attention-TP group.
        self._dp_rank = get_parallel().attn_dp_rank
        logger.info("Building the SGLang scheduler...")
        self._scheduler = Scheduler(server_args, PortArgs.init_new(server_args))
        if config.num_speculative_tokens > 0:
            self._check_speculative_state_pool(max_num_seqs)
        # TODO(https://github.com/sgl-project/sglang/issues/48474): SGLang has no option
        # to drop the checkpoint generation config's EOS ids it adds to every request's
        # stops; the renderer's stop tokens (EOS included) are the only stops.
        self._scheduler.model_config.hf_eos_token_id = set()
        # TODO(https://github.com/sgl-project/sglang/issues/48473): SGLang has no
        # in-process output sink; stand in for the sockets to its detokenizer and
        # tokenizer processes, so results and aborts come here.
        self._output_collector = _OutputCollector(
            generator_name=generator_name,
            logs_aborts=get_parallel().attn_tp_rank == 0,
            enable_hierarchical_cache=self._scheduler.enable_hierarchical_cache,
            # A linear attention model's next turn resumes from the last state snapshot.
            snapshot_interval=(
                1
                if self._scheduler.token_to_kv_pool_allocator.state_slots is None
                else self._scheduler.server_args.mamba_track_interval
            ),
        )
        self._scheduler.output_streamer.send_to_detokenizer = self._output_collector
        self._scheduler.ipc_channels = dataclasses.replace(
            self._scheduler.ipc_channels, send_to_tokenizer=self._output_collector
        )
        # Built after graph capture, so it counts only real forwards.
        self._forward_token_counts = _ForwardTokenCounts(
            self._scheduler.tp_worker.model_runner
        )
        # Requests that finished outside `step()` (e.g. retracted during a model state
        # dict load), returned by the next `step()`.
        self._finished: list[FinishedRequest] = []
        # Sessions with a turn aborted for a non-finite logprob, and how many: their later
        # requests take a new cache salt (see add_requests).
        self._num_non_finite_aborts: dict[str, int] = {}
        # One rank per attention-DP rank logs `step`'s stats line, as SGLang's logging rank.
        self._logs_stats_line = get_parallel().attn_tp_rank == 0
        self._last_stats_line_time = time.monotonic()
        self._generator_name = generator_name
        # The collector's counts at the last stats line and at the last `log_stats`.
        self._counts_at_stats_line = _RequestCounts()
        self._counts_at_log_stats = _RequestCounts()
        self._has_logged_stats = False
        # The sessions of each rollout group with a request admitted, for
        # `release_sessions`.
        self._group_sessions: dict[int, set[str]] = {}
        # Requests held back so that they reuse a shared prompt's KV (see
        # add_requests), keyed by (priority, cache salt, prompt token ids). Each
        # value is the first admitted request with that key (the leader), which is
        # in SGLang's waiting queue, and the later requests with that key (its
        # followers), which the engine holds outside the queue. step() queues the
        # followers once the leader's prefill is done.
        # The key includes the priority, so a request never waits for a request of
        # lower priority (a newer rollout group), which SGLang would run later.
        # SGLang does not know about held requests, so its code that scans its
        # request lists skips them: e.g. SGLANG_REQ_WAITING_TIMEOUT (off by default)
        # never times them out.
        # TODO(https://github.com/sgl-project/sglang/issues/48963): SGLang could share
        # a prompt's KV among requests in one prefill batch, as vLLM's prefix cache
        # does; then drop the holding. The same hold inside SGLang's scheduler
        # (https://github.com/sgl-project/sglang/pull/49147) would also let us drop it.
        self._awaiting_prefill: dict[
            tuple[int, str | None, tuple[int, ...]], tuple[Req, list[Req]]
        ] = {}
        if not self._scheduler.enable_overlap:
            raise ValueError("SGLangEngine needs SGLang's overlap scheduler")
        # Read while no request holds memory: the unified pool's size drops while states are
        # allocated. A page is one token (`page_size=1`), so a block is a token.
        self._num_kv_cache_tokens = self._scheduler.token_to_kv_pool_allocator.size
        watermark_tokens = int(config.watermark * self._num_kv_cache_tokens)
        adder_class = _watermark_prefill_adder(
            self._scheduler.get_prefill_adder_class(), watermark_tokens
        )
        self._scheduler.get_prefill_adder_class = lambda: adder_class
        # Admission leaves out the watermark and the most one step can prefill: the room the
        # engine keeps free to admit a new turn.
        num_step_tokens = (
            self._scheduler.chunked_prefill_size or self._scheduler.max_prefill_tokens
        )
        self._num_free_floor_tokens = watermark_tokens + num_step_tokens
        self._init_event_loop()
        # Exclude the ~1.5M objects SGLang's modules and the build created from garbage
        # collection, as SGLang's freeze_gc does: each full collection (e.g. the engine
        # loop's after a model state dict load) otherwise traverses them for ~1s.
        gc.collect()
        gc.freeze()

    def _build_server_args(
        self,
        model: Decoder.Config,
        *,
        parallelism: InferenceParallelismConfig,
        model_path: str,
        max_num_seqs: int,
        param_dtype: str,
        gpu_memory_limit: float,
        max_num_batched_tokens: int | None,
        debug: DebugConfig,
        mooncake_master_address: str | None,
    ) -> ServerArgs:
        """Build SGLang's ``ServerArgs`` (see ``GenerationEngine`` for the arguments)."""
        server_kwargs: dict[str, Any] = dict(
            # Locates the checkpoint's generation config; the model config comes from
            # the TorchTitan config parser and the weights from the wrapper.
            model_path=model_path,
            model_config_parser=TORCHTITAN_CONFIG_PARSER,
            # Token-in-token-out: prompts and outputs are token ids.
            skip_tokenizer_init=True,
            dtype=param_dtype,
            # Data parallelism runs as SGLang's attention DP: one SGLang instance whose
            # TP group is the world, with a TP-wide attention group per DP rank. SGLang
            # steps every DP rank together, an idle one with an empty batch, as the
            # EP collectives across DP ranks need.
            tp_size=parallelism.data_parallel_degree
            * parallelism.tensor_parallel_degree,
            attn_dp_size=parallelism.data_parallel_degree,
            # SGLang sizes weights and the KV pool to this fraction and leaves activations
            # little room on top: at 0.8, Qwen3-0.6B (TP 2) peaks at 81% of GPU memory,
            # as with vLLM's gpu_memory_utilization=0.8.
            mem_fraction_static=gpu_memory_limit,
            # SGLang splits these over its DP ranks; the engine's are per DP rank.
            max_running_requests=max_num_seqs * parallelism.data_parallel_degree,
            context_length=model.max_context_length + CONTEXT_LENGTH_MARGIN,
            attention_backend=TORCHTITAN_VARLEN_ATTENTION_BACKEND,
            kv_cache_dtype=(
                "fp8_e4m3" if self.config.kv_cache_dtype == "fp8" else "auto"
            ),
            # SGLang's default for this backend (its 128-token pages are for its own
            # FA4 backend). 128-token pages would put batch-invariant decode on FA4's
            # SwapAB kernel, which does not match prefill bitwise (see vLLM's
            # _FA4PageSize).
            page_size=1,
            # Smaller `priority` runs first and is preempted last; EngineRequest.group_id
            # (-1 for all validation) puts older groups first (see its docstring).
            # SGLang breaks ties by when a request entered its waiting queue, and
            # every TP rank enqueues in the same order, so all ranks schedule alike.
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=True,
            # Each finished request references its session's cached prefix until the
            # session is released, so its next turn finds it: eviction takes
            # unreferenced KV first, and referenced KV only when nothing else is left.
            enable_session_radix_cache=True,
            # Linear attention (GDN, KDA) models: while decoding, SGLang's extra_buffer
            # prefix cache snapshots each request's state every 64 tokens. A session's
            # next turn resumes from the previous turn's last snapshot, so it
            # recomputes at most the previous turn's last 63 tokens (up to 255 with
            # SGLang's default of 256). KDA needs a multiple of 64: its decode
            # snapshots assume an empty replay state.
            mamba_track_interval=64,
            # As vLLM's priority policy: only a running request that can't grow preempts,
            # lowest priority first. SGLang's default lets a waiting request of a much older
            # group retract running ones once its running cap is full.
            disable_priority_preemption=True,
            retraction_policy="priority",
            disable_cuda_graph=self.config.cuda_graph == "none",
            # The wrapper loads its weights when SGLang builds it.
            skip_server_warmup=True,
            log_level="warning",
        )
        has_linear_attention = any(
            isinstance(layer.attention, LinearAttention.Config)
            for layer in model.layers
        )
        num_speculative_tokens = self.config.num_speculative_tokens
        if num_speculative_tokens == 0 and has_linear_attention:
            # KV and GDN / KDA states share one pool, so memory one does not use can
            # hold the other (see the README). SGLang builds it for hybrid models only.
            # With drafts, ReplaySSM needs SGLang's separate state pool: the unified
            # one has no ReplaySSM rings at the pinned SGLang.
            server_kwargs["enable_unified_memory"] = True
        if num_speculative_tokens > 0:
            # TODO: build the draft from a TorchTitan Qwen3.5 MTP module, which drops the
            # draft's config parse and GDN backend patches (registry.py). TorchTitan has
            # no Qwen3.5 MTP module yet.
            server_kwargs.update(
                # NEXTN builds the checkpoint's MTP head as the draft (an EAGLE chain).
                speculative_algorithm="NEXTN",
                speculative_num_steps=num_speculative_tokens,
                # One draft per position: TorchTitan's attention runs causal rows only.
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=num_speculative_tokens + 1,
                # The draft samples its tokens and the model keeps each with
                # probability min(1, p_model / p_draft). SGLang's default keeps the
                # draft's argmax with probability p_model, which accepts fewer at
                # temperature 1.
                speculative_use_rejection_sampling=True,
                # The draft attends over the whole context k times per step.
                speculative_draft_attention_backend="flashinfer",
                # SGLang parses the draft's config with the model's parser; only the
                # draft's parse carries this file (see TorchTitanConfigParser).
                decrypted_draft_config_file=os.path.join(model_path, "config.json"),
                # GDN verify keeps, per running request, a ring of the accepted
                # tokens' records instead of one recurrent state per draft (576 MiB
                # per request on Qwen3.5-27B at k = 3).
                enable_linear_replayssm_spec=True,
            )

        # A decode batch holds up to max_num_seqs requests; SGLang runs a decode batch
        # above its largest graph eagerly, so capture up to that many.
        cuda_graph_config: dict[str, dict[str, Any]] = {
            "decode": {"max_bs": max_num_seqs}
        }
        if self.config.cuda_graph == "full":
            # Full graphs also capture attention, whose eager CPU cost otherwise
            # dominates small prefills. SGLang runs a prefill batch eagerly if it
            # has more requests than full_prefill_max_req. A prefill batch has at
            # most max_num_seqs requests, so with that many slots every prefill
            # batch runs in a graph.
            cuda_graph_config["prefill"] = {
                "backend": "full",
                "full_prefill_max_req": max_num_seqs,
            }
        elif self.config.cuda_graph == "breakable":
            cuda_graph_config["prefill"] = {"backend": "breakable"}
            # Attention DP keeps the linear attention extend eager, with no tables
            # (TorchTitanLinearAttnBackend.supports_prefill_graph_extend).
            if parallelism.data_parallel_degree == 1 and has_linear_attention:
                # At most 256 requests per prefill batch; SGLang runs the rest in the next
                # prefill step. The prefill graphs keep a table row per request, and each
                # row costs GPU time in every GDN or KDA layer: 1,024 rows add about 3 ms to
                # a 2,048-token Qwen3.5-0.8B prefill (13 ms with 256 rows, one GB300).
                server_kwargs["prefill_max_requests"] = 256
        else:
            server_kwargs["disable_prefill_cuda_graph"] = True
        if self.config.cuda_graph != "none":
            server_kwargs["cuda_graph_config"] = cuda_graph_config

        if max_num_batched_tokens is not None:
            server_kwargs["chunked_prefill_size"] = (
                max_num_batched_tokens * parallelism.data_parallel_degree
            )
        if debug.seed is not None:
            server_kwargs["random_seed"] = debug.seed
            # SGLang samples with each request's seed only in deterministic mode,
            # which samples with its PyTorch backend.
            server_kwargs["enable_deterministic_inference"] = True
        if debug.batch_invariant:
            # SGLang's custom all-reduce picks its algorithm by message size.
            server_kwargs["disable_custom_all_reduce"] = True
        assert server_kwargs.keys() <= _TORCHTITAN_SERVER_ARGS, (
            server_kwargs.keys() - _TORCHTITAN_SERVER_ARGS
        )
        if has_linear_attention:
            # Keep at most 1 GDN / KDA state per prefix-tree path, so admission can count them
            # (kv_cache_capacity); extra_server_args may set another cap.
            # TODO: drop once the pin passes SGLang 33731cdde, which derives this cap (1 at its
            #   default hybrid_cache_checkpoints_level); the pinned SGLang's default is -1, no cap.
            server_kwargs["mamba_max_states_per_path"] = 1
        server_kwargs.update(self.config.extra_server_args)
        if mooncake_master_address is not None:
            extra_config = json.loads(
                server_kwargs["hicache_storage_backend_extra_config"]
            )
            extra_config["master_server_address"] = mooncake_master_address
            server_kwargs["hicache_storage_backend_extra_config"] = json.dumps(
                extra_config
            )
        return ServerArgs(**server_kwargs)

    def _check_speculative_state_pool(self, max_num_seqs: int) -> None:
        """Check the GDN state pool SGLang built for verify steps:

        ReplaySSM rings missing     raise: SGLang dropped enable_linear_replayssm_spec
        running requests < asked    warn: SGLang's state cache cut max_running_requests, and
                                    requests above its cap wait in its queue
        """
        model_runner = self._scheduler.tp_worker.model_runner
        state_pool = model_runner.attn_backend.linear_attn_backend.state_pool
        if state_pool.mamba_cache.replayssm_d is None:
            raise RuntimeError(
                "SGLang built no ReplaySSM rings for the GDN verify "
                "(enable_linear_replayssm_spec); see _patch_replayssm_gate"
            )

        # Logged at every start: the cap moves with free GPU memory.
        num_state_slots = get_schedule().max_mamba_cache_size
        # TODO: SGLang has no public field for the slots it sets aside per running request
        #   (its base 3 plus tracking slots), so this calls its private sizing method.
        #   kv_cache_capacity's running count is 1 more at mamba_max_states_per_path 1 to 3.
        state_slots_per_request = (
            model_runner.kv_cache_configurator._calculate_mamba_ratio()
        )
        logger.info(
            "SGLang's GDN state cache: %d state slots, %d per running request, so at most %d "
            "running requests; max_num_seqs=%d",
            num_state_slots,
            state_slots_per_request,
            num_state_slots // state_slots_per_request,
            max_num_seqs,
        )

        num_running_requests = self._scheduler.max_running_requests
        if num_running_requests < max_num_seqs:
            logger.warning(
                "SGLang runs at most %d requests at once, fewer than max_num_seqs=%d: its GDN "
                "state cache holds %d state slots, %d per running request. Requests above %d "
                "wait in SGLang's queue.",
                num_running_requests,
                max_num_seqs,
                num_state_slots,
                state_slots_per_request,
                num_running_requests,
            )

    def _init_event_loop(self) -> None:
        """Set up what SGLang's ``run_event_loop`` sets before its event loop."""
        # TODO(https://github.com/sgl-project/sglang/issues/48472): mirrors the pinned
        # SGLang version's run_event_loop, private fields included; SGLang has no public
        # API to run its loop one iteration at a time.
        scheduler = self._scheduler
        scheduler._war_barrier_enabled = is_war_barrier_enabled()
        scheduler.enable_skip_finishing_decode = True
        scheduler.result_queue = deque()
        # The schedule stream must differ from the forward stream to overlap them.
        if (
            scheduler.schedule_stream.cuda_stream
            == scheduler.forward_stream.cuda_stream
        ):
            scheduler.schedule_stream = allocate_distinct_stream(
                scheduler.device_module, (scheduler.forward_stream,)
            )

    @property
    def data_parallel_size(self) -> int:
        return self._dp_size

    def kv_cache_capacity(self) -> KVCacheCapacity:
        """Return the KV tokens admission may fill, the GDN state pool's slots if it has its
        own, and what one session takes in them; it reads only sizes the build fixed.

        The tokens are the pool minus the room the engine keeps free:

            27B on one GB300: 3,278,269 - 327,826 (watermark 0.1) - 16,384 (a prefill chunk)
                              = 2,934,059
        """
        # 0 or less when the pool is no larger than the free room (`KVRoomAdmission.__init__` raises).
        num_blocks = self._num_kv_cache_tokens - self._num_free_floor_tokens

        allocator = self._scheduler.token_to_kv_pool_allocator
        if allocator.state_slots is None:
            return KVCacheCapacity(
                num_blocks=num_blocks,
                attention_block_sizes=(1,),
                blocks_per_state=0,
                num_idle_states=0,
                num_running_states=0,
            )

        # SGLang's soft cap on the states per prefix-tree path (-1: none) skips forks and states
        # a call holds (MambaComponent._evict_excess_path_states). So even at 1 an idle session
        # keeps up to 3: its last state, the one its last call held, and its group prompt's (a
        # fork, or held by a sibling's call).
        states_per_path = self._scheduler.server_args.mamba_max_states_per_path
        if states_per_path == -1:
            raise ValueError(
                "Admission counts the linear attention (GDN, KDA) states an idle session "
                "keeps, but extra_server_args sets mamba_max_states_per_path=-1, which keeps "
                "every state: leave it unset (the engine caps it at 1) or set a cap"
            )

        # TODO: each session is charged its group prompt's state, so a group of G idle sessions
        #   holds at most 2G + 1 states but is charged 3G (15 slots too many for a group of 16).
        #   A per-group charge in KVRoomAdmission removes that; it changes the admission API.
        num_idle_states = max(states_per_path, 3)

        # A running request takes a live slot and its tracking slots, and its session's cached
        # states stay.
        num_running_states = (
            num_idle_states
            + 1
            + self._scheduler.req_to_token_pool.mamba_ping_pong_track_buffer_size
        )

        if isinstance(allocator, ChainAllocator):
            # The unified pool: a state takes `state_slot_cost` tokens of the shared pool. Its
            # state slots split the same bytes, so counting tokens also bounds them.
            return KVCacheCapacity(
                num_blocks=num_blocks,
                attention_block_sizes=(1,),
                blocks_per_state=allocator.admission_rules().state_slot_cost,
                num_idle_states=num_idle_states,
                num_running_states=num_running_states,
            )

        # Unified memory off: states take slots of a pool of their own.
        return KVCacheCapacity(
            num_blocks=num_blocks,
            attention_block_sizes=(1,),
            blocks_per_state=0,
            num_idle_states=num_idle_states,
            num_running_states=num_running_states,
            num_state_slots=allocator.state_slots.size,
        )

    @property
    def data_parallel_rank(self) -> int:
        return self._dp_rank

    @property
    def prefetched_model_state_dict(self) -> dict[str, torch.Tensor] | None:
        return self._get_model().model_state_dict_loader.prefetched_model_state_dict

    def add_requests(
        self, requests: list[EngineRequest]
    ) -> list[tuple[str, Exception]]:
        """Admit ``requests`` in order and return the ``(request_id, error)`` of each request
        SGLang rejected.

        A request with invalid sampling parameters or prompt token ids is rejected
        before SGLang sees it.
        SGLang validates the rest as it admits a request and aborts an invalid one
        instead of raising, so that rejection is the abort, before SGLang schedules it.
        The checks are deterministic, so every TP rank rejects the same requests.

        Requests that share a prompt reuse its KV. If a request's prompt, priority
        and cache salt match those of an admitted request whose prefill is not done
        yet (admitted in this call or an earlier one), the engine holds the new
        request outside SGLang's waiting queue until that prefill is done; the
        held request then reads the prompt's KV from SGLang's radix cache. Without
        holding, SGLang would prefill a rollout group's samples in one batch and
        each would compute the whole prompt, because SGLang caches a request's KV
        only after its prefill. SGLang's own parallel sampling (n > 1) prefills
        the prompt once first for the same reason.
        """
        sglang_requests = []
        rejected: list[tuple[str, Exception]] = []
        vocab_size = self._scheduler.model_config.vocab_size
        for request in requests:
            prompt = request.prompt.token_ids
            # SGLang checks only the prompt's length. At TP > 1, the vocab-parallel
            # embedding would embed an out-of-range id as zeros, without an error.
            if not prompt or min(prompt) < 0 or max(prompt) >= vocab_size:
                message = (
                    f"prompt token ids must be non-empty and in [0, {vocab_size}), got "
                    f"{len(prompt)} ids in [{min(prompt, default=None)}, "
                    f"{max(prompt, default=None)}]"
                )
                rejected.append((request.request_id, ValueError(message)))
                continue
            try:
                sampling_params = self._build_sampling_params(
                    request.sampling, prompt_length=len(prompt)
                )
            except ValueError as error:
                rejected.append((request.request_id, error))
                continue
            # With a reset on model state dict load, the cache only ever holds KV of
            # the current weights, which every request can share. Without one, salt
            # by the pinned version, so a request only reuses KV computed under it.
            cache_salt = (
                None
                if self._reset_kv_cache_on_model_state_dict_load
                else str(request.min_policy_version)
            )
            # A session whose turn was aborted for a non-finite logprob starts over under a
            # new salt: the cached KV that turn read may be what broke it, and the retry would
            # read it again. GRPO siblings keep the old salt; one that also reads bad KV in the
            # shared prompt aborts once, then starts over too.
            num_aborts = self._num_non_finite_aborts.get(request.routing_session_id, 0)
            if num_aborts > 0:
                cache_salt = f"{cache_salt or ''}/non-finite-abort-{num_aborts}"
            sglang_request = TokenizedGenerateReqInput(
                rid=request.request_id,
                input_text=None,
                input_ids=array("q", prompt),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=sampling_params,
                return_logprob=True,
                # Only the sampled tokens' logprobs, none of the prompt's.
                logprob_start_len=-1,
                top_logprobs_num=request.sampling.num_topk_logprobs,
                token_ids_logprob=None,
                stream=False,
                priority=max(request.group_id, -1),
                cache_salt=cache_salt,
                session_id=request.routing_session_id,
            )
            sglang_requests.append(sglang_request)
            # None for a late request of a released group: it starts no session.
            if request.routing_session_id is not None:
                self._group_sessions.setdefault(request.group_id, set()).add(
                    request.routing_session_id
                )
        with self._scheduler.device_module.StreamContext(
            self._scheduler.schedule_stream
        ):
            self._scheduler.process_input_requests(sglang_requests)
        admitted = {request.rid for request in sglang_requests}
        # SGLang queues a request that fails validation (e.g. a prompt too long) as
        # aborted, to report at its next schedule; take it back out.
        invalid = self._scheduler.waiting_queue.take(
            lambda req: req.rid in admitted and isinstance(req.to_finish, FINISH_ABORT)
        )
        rejected.extend((req.rid, ValueError(req.to_finish.message)) for req in invalid)
        arrival_times = {
            request.request_id: request.arrival_time for request in requests
        }
        queued: dict[str, Req] = {}
        for req in self._scheduler.waiting_queue:
            if req.rid in admitted:
                self._output_collector.admit(req, arrival_times[req.rid])
                queued[req.rid] = req
        held = set()
        # In admission order, so every TP rank picks the same leaders.
        for req in queued.values():
            key = (req.priority, req.cache_salt, tuple(req.origin_input_ids))
            if key in self._awaiting_prefill:
                self._awaiting_prefill[key][1].append(req)
                held.add(req.rid)
            else:
                self._awaiting_prefill[key] = (req, [])
        self._scheduler.waiting_queue.take(lambda req: req.rid in held)
        for finished, abort_message in self._output_collector.take():
            if finished.request_id in admitted:
                assert (
                    abort_message is not None
                ), f"{finished.request_id} finished while being admitted"
                rejected.append((finished.request_id, ValueError(abort_message)))
            else:
                self._finished.append(finished)
        # The collector reports a request's metrics from what admit() recorded.
        unqueued = admitted - queued.keys() - {request_id for request_id, _ in rejected}
        assert not unqueued, f"not in SGLang's waiting queue: {sorted(unqueued)}"
        return rejected

    def _build_sampling_params(
        self, sampling: SamplingConfig, *, prompt_length: int
    ) -> SamplingParams:
        """Translate a ``SamplingConfig`` into SGLang ``SamplingParams`` (n=1).

        As in vLLM, prompt and output together take at most the model's
        ``max_context_length`` tokens; SGLang's own cap is above it (see
        ``CONTEXT_LENGTH_MARGIN``). SGLang rejects a prompt of ``max_context_length``
        tokens or more.
        """
        if sampling.seed is not None and not self._honors_request_seeds:
            raise ValueError(
                "SGLangEngine samples with per-request seeds only when the generator's "
                "DebugConfig.seed is set"
            )
        params = SamplingParams(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            max_new_tokens=min(
                sampling.max_tokens, max(self._max_context_length - prompt_length, 0)
            ),
            stop_token_ids=sampling.stop_token_ids,
            sampling_seed=sampling.seed,
            n=1,
        )
        params.normalize(None)
        params.verify(self._scheduler.model_config.vocab_size)
        return params

    def has_unfinished_requests(self) -> bool:
        """Whether any admitted request of any DP rank is still running or held, or
        finished and not yet returned by ``step()``.

        With data parallelism, a collective over all ranks: each ``step()`` is one, so
        every DP rank steps until all are done, as vLLM's DP engines do.
        """
        unfinished = (
            bool(self._finished)
            or bool(self._awaiting_prefill)
            or not self._scheduler.is_fully_idle()
        )
        if self._dp_size == 1:
            return unfinished
        # NOTE: a CPU (gloo) all-reduce on every call, i.e. every step, over the DP x
        # TP world: SGLang's attention DP has no DP-only group. VLLMEngine (vLLM's
        # has_unfinished_requests) does the same over vLLM's DP group.
        flag = torch.tensor([unfinished], dtype=torch.int32)
        dist.all_reduce(
            flag, op=dist.ReduceOp.MAX, group=get_parallel().tp_group.cpu_group
        )
        return bool(flag.item())

    def step(self) -> list[FinishedRequest]:
        """Run one iteration of SGLang's event loop, a collective over all DP and TP
        ranks, and return the requests whose results it processed.

        A request whose generated tokens include a NaN or -inf logprob is aborted and
        returned with finish reason "abort" and no tokens (see ``_OutputCollector``); its
        session's later requests read no KV cached before the abort.
        """
        scheduler = self._scheduler
        # As SGLang's own event loops; the model's TP all-reduces take their fast
        # path only with grad mode off.
        with torch.no_grad(), scheduler.device_module.StreamContext(
            scheduler.schedule_stream
        ):
            _overlap_event_loop_iteration(scheduler)
            # SGLang runs one more decode step for an aborted request, then finishes it.
            # abort_request also drops a retracted request from SGLang's waiting queues.
            for request_id in self._output_collector.take_requests_to_abort():
                scheduler.abort_request(AbortReq(rid=request_id))
            # When SGLang processes a prefill's results, it appends the request's
            # first output token and inserts the prompt's KV into its radix cache.
            # So once a leader has an output token (or has finished), queue its
            # followers (see add_requests).
            released = []
            for key, (leader, followers) in list(self._awaiting_prefill.items()):
                if leader.output_ids or leader.finished():
                    del self._awaiting_prefill[key]
                    released.extend(followers)
            # join() keeps the followers' wait queue entry times, which SGLang uses to
            # order requests of equal priority, so they keep their place in line.
            scheduler.waiting_queue.join(released)
        finished, self._finished = self._finished, []
        finished.extend(request for request, _ in self._output_collector.take())
        # Re-salt each session that had a non-finite abort (see add_requests). Releasing its
        # radix references makes the KV under its old salt evictable now; SGLang reopens the
        # session at its next request.
        for session_id in self._output_collector.take_non_finite_session_ids():
            self._num_non_finite_aborts[session_id] = (
                self._num_non_finite_aborts.get(session_id, 0) + 1
            )
            self._scheduler.tree_cache.release_radix_session(session_id)

        if finished:
            # One request carries the forward token counts since the previous carrier,
            # so each forward is counted at most once.
            metrics_inputs = finished[0].metrics_inputs
            (
                metrics_inputs.num_engine_unpadded_tokens,
                metrics_inputs.num_engine_padded_tokens,
            ) = self._forward_token_counts.pop()

        now = time.monotonic()
        if (
            self._logs_stats_line
            and now - self._last_stats_line_time >= _STATS_LINE_INTERVAL_S
        ):
            self._last_stats_line_time = now
            self._log_stats_line()
        return finished

    def _log_stats_line(self) -> None:
        """Log the numbers of SGLang's "Decode batch" line (hidden: the engine runs SGLang at
        log level "warning"), plus the requests held for a shared prompt, the cached tokens,
        the finished requests' counts since the last line (`_RequestCounts`), and with HiCache
        each host pool's use:

            SGLang engine: #running-req: 34, #queue-req: 2, #held-req: 5, #full token:
            2652000, full token usage: 0.81, mamba num: 244, mamba usage: 0.40, #cached
            token: 310000, gen throughput (token/s): 1234.50, reusable history: 812000
            tokens, 0.42% computed, host-loaded: 1.10% of 905000 prompt tokens,
            retractions: 0, host kv: 1200000 / 1361418, host mamba: 200 / 251
        """
        scheduler = self._scheduler
        pool_stats = scheduler.pool_stats_observer.get_pool_stats()
        num_held_requests = sum(
            len(followers) for _, followers in self._awaiting_prefill.values()
        )
        counts = self._output_collector.counts
        window = counts.since(self._counts_at_stats_line)
        self._counts_at_stats_line = dataclasses.replace(counts)
        host_pools = ""
        if scheduler.enable_hierarchical_cache:
            host_pools = "".join(
                f", host {entry.name.value}: "
                f"{entry.host_pool.size - entry.host_pool.available_size()} / "
                f"{entry.host_pool.size}"
                for entry in scheduler.tree_cache.host_pool_group.entries
            )
        logger.info(
            "SGLang engine: #running-req: %d, #queue-req: %d, #held-req: %d, %s, "
            "#cached token: %d, gen throughput (token/s): %.2f, reusable history: %d "
            "tokens, %.2f%% computed, host-loaded: %.2f%% of %d prompt tokens, "
            "retractions: %d%s",
            len(scheduler.running_batch.reqs),
            len(scheduler.waiting_queue),
            num_held_requests,
            ", ".join(pool_stats.get_decode_usage_msg_parts()),
            pool_stats.full_evictable_size,
            scheduler.metrics_reporter.last_gen_throughput,
            window.num_reusable_tokens,
            _percent(window.num_computed_reusable_tokens, window.num_reusable_tokens),
            _percent(window.num_host_loaded_tokens, window.num_prompt_tokens),
            window.num_prompt_tokens,
            window.num_retractions,
            host_pools,
        )

    def log_stats(self, step: int) -> None:
        """Log the counts during step `step` (`_RequestCounts`, this rank's requests), for the
        run's monitor:

            generator_3 during step 12: 1 requests aborted for a non-finite logprob since the
            last step (5 in total), 37 sessions released, reusable history: 8765432 tokens,
            0.42% computed, host-loaded: 1.10% of 9876543 prompt tokens, retractions: 0

        The first call's window starts at the engine's start-up: "generator_3 before step 13: ...".
        """
        # Called on the actor's thread while the engine loop steps: a copy taken mid-update
        # is off by one request.
        counts = self._output_collector.counts
        window = counts.since(self._counts_at_log_stats)
        self._counts_at_log_stats = dataclasses.replace(counts)
        window_label = (
            f"during step {step}"
            if self._has_logged_stats
            else f"before step {step + 1}"
        )
        self._has_logged_stats = True
        logger.info(
            "%s %s: %d requests aborted for a non-finite logprob since the last step "
            "(%d in total), %d sessions released, reusable history: %d tokens, %.2f%% "
            "computed, host-loaded: %.2f%% of %d prompt tokens, retractions: %d",
            self._generator_name,
            window_label,
            window.num_non_finite_aborts,
            counts.num_non_finite_aborts,
            window.num_released_sessions,
            window.num_reusable_tokens,
            _percent(window.num_computed_reusable_tokens, window.num_reusable_tokens),
            _percent(window.num_host_loaded_tokens, window.num_prompt_tokens),
            window.num_prompt_tokens,
            window.num_retractions,
        )

    def load_model_state_dict(
        self, fetch: Callable[[dict[str, torch.Tensor]], Iterable[str]]
    ) -> None:
        """Fetch the model state dict into the model's weights one FSDP group at a time,
        and reset the KV cache when configured."""
        # TODO: the results of the batch in flight at a load are processed after it, so
        # a request that finishes in that batch is reported at the new policy version
        # though its last token came from the old weights.
        scheduler = self._scheduler
        # On the schedule stream, as SGLang handles these requests: the scheduler's
        # GPU bookkeeping (e.g. the KV pool's free pages) lives there.
        with scheduler.device_module.StreamContext(scheduler.schedule_stream):
            if self._reset_kv_cache_on_model_state_dict_load:
                # Retract running requests to the waiting queue, so they recompute
                # their KV under the new weights; this processes the in-flight
                # batch's results.
                scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))
            # The overlap loop may have a forward in flight, which reads the weights.
            scheduler.schedule_stream.wait_stream(scheduler.forward_stream)
            # SGLang's watchdog signals the parent process when the batch it last saw
            # scheduled makes no progress for watchdog_timeout, and a load takes as
            # long as its fetch. pause_generation clears the batch in the reset path.
            scheduler.cur_batch_for_debug = None
            self._get_model().model_state_dict_loader.load(fetch)
            scheduler.forward_stream.wait_stream(scheduler.schedule_stream)
            if self._reset_kv_cache_on_model_state_dict_load:
                self._finished.extend(
                    request for request, _ in self._output_collector.take()
                )
                if not scheduler.flush_cache(empty_cache=False):
                    raise RuntimeError("SGLang did not flush its KV cache")
                scheduler.continue_generation(
                    ContinueGenerationReqInput(torch_empty_cache=False)
                )

    def release_sessions(self, session_ids: list[str], group_ids: list[int]) -> None:
        released = set(session_ids)
        for group_id in group_ids:
            released |= self._group_sessions.pop(group_id, set())
        # Sorted, not set order: string hashes differ per process, and every TP rank
        # must release in the same order.
        for session_id in sorted(released):
            self._num_non_finite_aborts.pop(session_id, None)
            self._scheduler.tree_cache.release_radix_session(session_id)
        self._output_collector.release_sessions(released)

    def shutdown(self) -> None:
        """Nothing to release: the scheduler runs in this process, which the actor
        framework tears down."""

    def _get_model(self):
        """The ``SGLangModelWrapper`` the scheduler runs."""
        return self._scheduler.tp_worker.model_runner.model


def _watermark_prefill_adder(
    adder_class: type[PrefillAdder], watermark_tokens: int
) -> type[PrefillAdder]:
    """Subclass SGLang's prefill adder so a new request also leaves `watermark_tokens` KV
    tokens free while another request runs, as vLLM's watermark. Each engine binds its own
    count, so two engines in one process never share it.

    Example, 1,000 free tokens (SGLang's free + evictable, minus its reserve for running
    requests' replies), watermark_tokens = 500, a new request that needs 600 (its prompt and
    its own reply reserve):

        another request runs     waits (400 left < 500)
        nothing runs             admitted
        a mid-prefill chunk      not gated (SGLang's `add_chunked_req`)
    """

    class _WatermarkPrefillAdder(adder_class):
        def add_one_req(self, req, has_chunked_req, truncation_align_size):
            runs = bool(self.can_run_list) or not self.running_batch.is_empty()
            held = watermark_tokens if runs else 0
            self.memory_budget.total_offset += held
            try:
                return super().add_one_req(req, has_chunked_req, truncation_align_size)
            finally:
                self.memory_budget.total_offset -= held

    return _WatermarkPrefillAdder


class _OutputCollector:
    """Stands in for the scheduler's sockets to the tokenizer and detokenizer processes.

    No tokenization or detokenization runs (``skip_tokenizer_init``): the scheduler
    still sends its token ids and aborts to those processes, and this object receives
    them instead.

    SGLang sends a request's tokens and logprobs in increments: every
    ``SGLANG_FORCE_STREAM_INTERVAL`` tokens even without streaming, and the rest when it
    finishes. The collector concatenates them and keeps each finished request with its
    abort message (None unless SGLang aborted it), and its metrics inputs from the
    timestamps of SGLang's request object.

    A request whose increment holds a NaN or -inf logprob is returned with finish reason
    "abort" and no tokens, so no such logprob reaches the trainer. If it is still
    running, ``take_requests_to_abort`` lists it for the engine to abort; SGLang sends an
    increment at least every ``SGLANG_FORCE_STREAM_INTERVAL`` tokens:

        increment for "g3/r1":  logprobs [-0.4, nan, -0.9], not finished
        -> take_requests_to_abort() == ["g3/r1"]; once SGLang finishes it:
           FinishedRequest(request_id="g3/r1", token_ids=[], finish_reason="abort")
    """

    def __init__(
        self,
        *,
        generator_name: str,
        logs_aborts: bool,
        enable_hierarchical_cache: bool,
        snapshot_interval: int,
    ) -> None:
        self._generator_name = generator_name
        # Whether this rank logs each abort (attention TP rank 0; TP ranks abort alike).
        self._logs_aborts = logs_aborts
        # With HiCache, report the cached prompt tokens loaded from host memory or storage.
        self._enable_hierarchical_cache = enable_hierarchical_cache
        # Tokens and logprobs received so far, per unfinished request.
        self._partial: dict[str, _PartialRequest] = {}
        self._finished: list[tuple[FinishedRequest, str | None]] = []
        # Requests with a NaN or -inf logprob, and those of them still to abort.
        self._non_finite: set[str] = set()
        self._requests_to_abort: list[str] = []
        # The sessions of the requests that finished aborted for a non-finite logprob.
        self._non_finite_session_ids: list[str] = []
        # SGLang's request object, the arrival time and the first wait queue entry
        # time of each admitted request. SGLang restamps its wait queue entry time
        # when it retracts the request.
        self._admitted: dict[str, tuple[Req, float, float]] = {}
        # A next turn reuses its session's last turn rounded down to this many tokens.
        self._snapshot_interval = snapshot_interval
        # Each open session's last finished turn (prompt + reply): the length a next turn can
        # reuse (`_count_prompt`), and the hash of those tokens.
        self._last_turns: dict[str, tuple[int, int]] = {}
        self.counts = _RequestCounts()

    def admit(self, req: Req, arrival_time: float) -> None:
        """Record an admitted request, for its metrics inputs when it finishes."""
        self._admitted[req.rid] = (
            req,
            arrival_time,
            req.time_stats.wait_queue_entry_time,
        )

    def send_output(self, output: Any, recv_obj: Any = None) -> None:
        """The sockets' send: token increments (``BatchTokenIDOutput``) and aborts."""
        if isinstance(output, BatchTokenIDOutput):
            self._receive_tokens(output)
        elif isinstance(output, AbortReq):
            partial = self._partial.pop(output.rid, _PartialRequest())
            admitted = self._admitted.pop(output.rid, None)
            if output.rid in self._non_finite:
                self._non_finite.remove(output.rid)
                partial = _PartialRequest()
                self._record_non_finite_session(admitted)
            reason = output.finished_reason or {}
            self._finished.append(
                (
                    FinishedRequest(
                        request_id=output.rid,
                        token_ids=partial.token_ids,
                        token_logprobs=partial.token_logprobs,
                        finish_reason="abort",
                        metrics_inputs=RequestMetricsInputs(
                            num_cached_tokens=None, has_stats=False
                        ),
                    ),
                    reason.get("message", "aborted by SGLang"),
                )
            )

    def take(self) -> list[tuple[FinishedRequest, str | None]]:
        """Return the requests finished since the last call, each with its abort
        message (None unless SGLang aborted it)."""
        finished, self._finished = self._finished, []
        return finished

    def take_non_finite_session_ids(self) -> list[str]:
        """Return the sessions of the requests that finished aborted for a non-finite
        logprob since the last call, in finish order."""
        session_ids, self._non_finite_session_ids = self._non_finite_session_ids, []
        return session_ids

    def release_sessions(self, session_ids: Iterable[str]) -> None:
        """Forget released sessions' last turns, and count the sessions that had one."""
        for session_id in session_ids:
            if self._last_turns.pop(session_id, None) is not None:
                self.counts.num_released_sessions += 1

    def _record_non_finite_session(
        self, admitted: tuple[Req, float, float] | None
    ) -> None:
        self.counts.num_non_finite_aborts += 1
        # None: SGLang aborted the request while admitting it. A late request has no session.
        if admitted is not None and admitted[0].session_id is not None:
            self._non_finite_session_ids.append(admitted[0].session_id)

    def take_requests_to_abort(self) -> list[str]:
        """Return the running requests that got a NaN or -inf logprob since the last call.

        SGLang's abort matches every request id that starts with the given one. So a request
        waits while another admitted request's id extends it:

            flagged "s7/request=1", admitted "s7/request=1" and "s7/request=10"
            -> take_requests_to_abort() == []; after "s7/request=10" finishes: ["s7/request=1"]

        A request that finishes first is dropped from the list; it still returns no tokens.
        """
        to_abort, waiting = [], []
        for request_id in self._requests_to_abort:
            # Finished meanwhile: the collector already returned it.
            if request_id not in self._non_finite:
                continue

            extended = any(
                other != request_id and other.startswith(request_id)
                for other in self._admitted
            )
            (waiting if extended else to_abort).append(request_id)
        self._requests_to_abort = waiting
        return to_abort

    def _receive_tokens(self, output: BatchTokenIDOutput) -> None:
        """Append each request's token and logprob increment, and finish the requests
        whose increment is their last."""
        offsets = output.output_ids_offsets
        for i, (request_id, reason) in enumerate(
            zip(output.rids, output.finished_reasons, strict=True)
        ):
            partial = self._partial.setdefault(request_id, _PartialRequest())
            partial.token_ids.extend(
                output.output_ids_flat[offsets[i] : offsets[i + 1]]
            )
            increment = output.output_token_logprobs_val[i]
            partial.token_logprobs.extend(increment)
            # Requests that ask for no top-k logprobs (top_logprobs_num=0) get no rows.
            if output.output_top_logprobs_val is not None:
                partial.topk_logprobs.extend(output.output_top_logprobs_val[i])
                partial.topk_token_ids.extend(output.output_top_logprobs_idx[i])
            # NaN fails every comparison, so this catches NaN as well as -inf.
            if request_id not in self._non_finite and not all(
                logprob > _LOGPROB_FLOOR for logprob in increment
            ):
                self._non_finite.add(request_id)
                if self._logs_aborts:
                    admitted = self._admitted.get(request_id)
                    prompt_tokens = "unknown"
                    if admitted is not None:
                        req = admitted[0]
                        num_host = req.cached_tokens_host + req.cached_tokens_storage
                        prompt_tokens = (
                            f"device-cached {req.cached_tokens - num_host}, host-loaded "
                            f"{num_host}, computed {len(req.origin_input_ids) - req.cached_tokens}"
                        )
                    logger.warning(
                        f"{self._generator_name}: aborting request {request_id} after "
                        f"{len(partial.token_ids)} generated tokens: a logprob is not finite "
                        f"(NaN or -inf). Prompt tokens: {prompt_tokens}"
                    )
                if reason is None:
                    self._requests_to_abort.append(request_id)
            if reason is None:
                continue
            del self._partial[request_id]
            if request_id in self._non_finite:
                self._non_finite.remove(request_id)
                self._record_non_finite_session(self._admitted.pop(request_id, None))
                self._finished.append(
                    (
                        FinishedRequest(
                            request_id=request_id,
                            token_ids=[],
                            token_logprobs=[],
                            finish_reason="abort",
                            metrics_inputs=RequestMetricsInputs(
                                num_cached_tokens=None, has_stats=False
                            ),
                        ),
                        "a generated token's logprob is not finite (NaN or -inf)",
                    )
                )
                continue
            token_ids, token_logprobs = partial.token_ids, partial.token_logprobs
            if len(token_logprobs) != len(token_ids):
                raise ValueError(
                    f"{request_id}: {len(token_ids)} tokens but "
                    f"{len(token_logprobs)} logprobs"
                )
            topk_token_ids, topk_logprobs = partial.topk_arrays(request_id)
            stats = output.request_stats[i] if output.request_stats else None
            num_cached_tokens = None if stats is None else stats.cached_tokens
            if reason["type"] == "abort":
                # SGLang may abort a request while admitting it, before admit().
                self._admitted.pop(request_id, None)
                metrics_inputs = RequestMetricsInputs(
                    num_cached_tokens=num_cached_tokens, has_stats=False
                )
            else:
                req, arrival_time, queued_ts = self._admitted.pop(request_id)
                metrics_inputs = _metrics_inputs(
                    req,
                    arrival_time=arrival_time,
                    queued_ts=queued_ts,
                    num_generation_tokens=len(token_ids),
                    num_cached_tokens=num_cached_tokens,
                )

            if self._enable_hierarchical_cache and stats is not None:
                # SGLang sends no breakdown when no prompt token was cached, and no
                # "storage" entry without a storage backend.
                cached_tokens_details = stats.cached_tokens_details or {}
                metrics_inputs.num_external_cached_tokens = cached_tokens_details.get(
                    "host", 0
                ) + cached_tokens_details.get("storage", 0)

            if reason["type"] != "abort":
                self._count_prompt(req, token_ids, metrics_inputs)

            finished = FinishedRequest(
                request_id=request_id,
                token_ids=token_ids,
                token_logprobs=token_logprobs,
                finish_reason=reason["type"],
                metrics_inputs=metrics_inputs,
                topk_token_ids=topk_token_ids,
                topk_logprobs=topk_logprobs,
            )
            abort_message = (
                reason.get("message", "aborted by SGLang")
                if reason["type"] == "abort"
                else None
            )
            self._finished.append((finished, abort_message))

    def _count_prompt(
        self,
        req: Req,
        reply_token_ids: list[int],
        metrics_inputs: RequestMetricsInputs,
    ) -> None:
        """Add a finished request's prompt tokens to `counts`, and keep its turn for its
        session's next turn.

        Its reusable history is the part of its session's last turn a cache can keep: prompt +
        reply less the last reply token (whose KV was never computed), rounded down to the
        snapshot interval. It counts if this prompt starts with that part. Example, interval 64:

            last turn   prompt 1,000 + reply 200 -> 1,199 tokens of KV -> the first 1,152
            this turn   prompt 1,700 that starts with those 1,152 (the reply's last tokens may
                        differ), 1,100 cached -> 52 computed
        """
        prompt = req.origin_input_ids
        num_cached_tokens = metrics_inputs.num_cached_tokens or 0
        counts = self.counts
        counts.num_prompt_tokens += len(prompt)
        counts.num_host_loaded_tokens += metrics_inputs.num_external_cached_tokens or 0
        counts.num_retractions += metrics_inputs.num_preemptions
        # A late request of a released group has no session.
        if req.session_id is None:
            return

        last_turn = self._last_turns.get(req.session_id)
        if last_turn is not None:
            num_reusable_tokens, reusable_hash = last_turn
            if (
                len(prompt) >= num_reusable_tokens
                and hash(tuple(prompt[:num_reusable_tokens])) == reusable_hash
            ):
                counts.num_reusable_tokens += num_reusable_tokens
                counts.num_computed_reusable_tokens += max(
                    num_reusable_tokens - num_cached_tokens, 0
                )

        turn = (*prompt, *reply_token_ids)
        num_reusable_tokens = (
            (len(turn) - 1) // self._snapshot_interval * self._snapshot_interval
        )
        self._last_turns[req.session_id] = (
            num_reusable_tokens,
            hash(turn[:num_reusable_tokens]),
        )


@dataclass(slots=True)
class _RequestCounts:
    """Finished requests' prompt tokens and other counts, since the engine started.

    Reusable history is what a session's next turn could read from its last turn
    (`_OutputCollector._count_prompt`); "computed" is the part of it SGLang prefilled again.
    """

    num_prompt_tokens: int = 0
    # Of the prompt tokens, those loaded from host memory or storage.
    num_host_loaded_tokens: int = 0
    num_reusable_tokens: int = 0
    num_computed_reusable_tokens: int = 0
    # Times SGLang sent the finished requests back to its waiting queue mid-decode.
    num_retractions: int = 0
    num_non_finite_aborts: int = 0
    # Released sessions with a finished turn.
    num_released_sessions: int = 0

    def since(self, earlier: _RequestCounts) -> _RequestCounts:
        """The counts after `earlier`, a copy of these taken before."""
        return _RequestCounts(
            **{
                count.name: getattr(self, count.name) - getattr(earlier, count.name)
                for count in dataclasses.fields(self)
            }
        )


def _percent(part: int, whole: int) -> float:
    return 100 * part / whole if whole else 0.0


@dataclass(slots=True)
class _PartialRequest:
    """One unfinished request's tokens and logprobs received so far."""

    token_ids: list[int] = field(default_factory=list)
    token_logprobs: list[float] = field(default_factory=list)
    # One row of SGLang's top-k per token, when the request asked for them.
    topk_token_ids: list[Any] = field(default_factory=list)
    topk_logprobs: list[Any] = field(default_factory=list)

    def topk_arrays(
        self, request_id: str
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The ``[num_tokens, k]`` int32 ids and float32 logprobs; None without top-k."""
        if not self.topk_logprobs:
            return None, None
        topk_token_ids = np.asarray(
            [np.asarray(row) for row in self.topk_token_ids], dtype=np.int32
        )
        topk_logprobs = np.asarray(
            [np.asarray(row) for row in self.topk_logprobs], dtype=np.float32
        )
        num_tokens = len(self.token_ids)
        if (
            topk_logprobs.ndim != 2
            or topk_logprobs.shape[0] != num_tokens
            or topk_token_ids.shape != topk_logprobs.shape
        ):
            raise ValueError(
                f"{request_id}: top-k rows of shape {topk_logprobs.shape} for "
                f"{num_tokens} tokens"
            )
        return topk_token_ids, topk_logprobs


def _metrics_inputs(
    req: Req,
    *,
    arrival_time: float,
    queued_ts: float,
    num_generation_tokens: int,
    num_cached_tokens: int | None,
) -> RequestMetricsInputs:
    """A finished request's metrics inputs, from the timestamps SGLang's scheduler
    stamps on its request object (which it exports only with its own metrics on)."""
    # TODO(https://github.com/sgl-project/sglang/issues/48482): reads SGLang's
    # per-request time stats directly; SGLang exports them
    # (RequestOutputStats.time_stats) only with enable_metrics, which also starts its
    # Prometheus collectors.
    time_stats = req.time_stats
    # SGLang stamps time.perf_counter(); arrival_time is rank 0's time.time().
    perf_counter_to_wall_clock = time.time() - time.perf_counter()
    return RequestMetricsInputs(
        num_cached_tokens=num_cached_tokens,
        has_stats=True,
        queued_ts=queued_ts,
        scheduled_ts=time_stats.forward_entry_time,
        first_token_ts=time_stats.prefill_finished_time,
        last_token_ts=time_stats.completion_time,
        first_token_latency=time_stats.prefill_finished_time
        + perf_counter_to_wall_clock
        - arrival_time,
        num_generation_tokens=num_generation_tokens,
        num_preemptions=req.retraction_count,
        num_verify_steps=req.spec_verify_ct,
    )


class _ForwardTokenCounts:
    """Counts the model runner's forward tokens before and after CUDA graph padding, in
    ``fill_from`` of each runner's buffers (eager, prefill graph, decode graph).

    Example: decodes of 3 and 5 requests replay the 4- and 8-row graphs -> pop() == (8, 12)
    """

    def __init__(self, model_runner: ModelRunner) -> None:
        self._num_unpadded_tokens = 0
        self._num_padded_tokens = 0
        # TODO: SGLang reports no CUDA graph padding counts, so this wraps a method of
        # each runner's buffers, private attributes included. MTP draft runners are not
        # counted.
        # One wrap per registry: SGLang may hand its eager runner as the prefill runner.
        registries = {}
        for runner in (
            model_runner.eager_runner,
            model_runner.prefill_cuda_graph_runner,
            model_runner.decode_cuda_graph_runner,
        ):
            if runner is None:
                continue
            registry = (
                runner._eager_registry
                if isinstance(runner, EagerRunner)
                else runner.buffer_registry
            )
            registries[id(registry)] = registry
        for registry in registries.values():
            registry.fill_from = self._counting(registry.fill_from)

    def pop(self) -> tuple[int, int]:
        """Return and reset ``(unpadded, padded)`` token counts since the last call."""
        counts = (self._num_unpadded_tokens, self._num_padded_tokens)
        self._num_unpadded_tokens = 0
        self._num_padded_tokens = 0
        return counts

    def _counting(self, fill_from: Callable[..., None]) -> Callable[..., None]:
        def counting_fill_from(
            forward_batch, *, raw_num_tokens: int, padded_num_tokens: int, **kwargs
        ) -> None:
            # An idle attention-DP rank replays a graph with no real token: no real batch
            # was padded.
            if raw_num_tokens > 0:
                self._num_unpadded_tokens += raw_num_tokens
                self._num_padded_tokens += padded_num_tokens
            fill_from(
                forward_batch,
                raw_num_tokens=raw_num_tokens,
                padded_num_tokens=padded_num_tokens,
                **kwargs,
            )

        return counting_fill_from


def _overlap_event_loop_iteration(scheduler: Scheduler) -> None:
    """One iteration of ``Scheduler.event_loop_overlap``, without receiving requests.

    The engine loop admits requests through ``add_requests`` instead.
    """
    # TODO(https://github.com/sgl-project/sglang/issues/48472): SGLang has no public
    # single-iteration API; this mirrors the loop body of the pinned SGLang version and
    # must be kept in sync with it.
    scheduler.increment_scheduler_iterations()

    def pop_and_process() -> None:
        batch, result = scheduler.result_queue.popleft()
        scheduler.process_batch_result(batch, result)

    process_last_batch_early = scheduler.should_process_last_batch_early(
        scheduler.last_batch
    )
    if process_last_batch_early:
        pop_and_process()

    plan = scheduler.get_next_batch_to_run(
        running_batch=scheduler.running_batch, last_batch=scheduler.last_batch
    )
    scheduler.running_batch = plan.running_batch
    batch = plan.batch_to_run
    scheduler.cur_batch_for_debug = batch

    if batch:
        batch_result = scheduler.run_batch(batch)
        scheduler._apply_war_barrier()
        scheduler.result_queue.append((batch.copy(), batch_result))
    else:
        batch_result = None
        scheduler._sched_idled = True

    if scheduler.last_batch:
        if not process_last_batch_early:
            pop_and_process()
    elif batch is None:
        scheduler.on_idle()

    scheduler.launch_batch_sample_if_needed(batch_result, batch)
    scheduler.last_batch = batch
