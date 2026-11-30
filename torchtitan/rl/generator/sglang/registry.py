# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Register the TorchTitan model class, config parser and attention backend with SGLang.

Per-engine TorchTitan config (``model_config``, ``parallelism``, ...) is captured in the
closure of a dynamic model class; SGLang's HF-shaped config carries only the fields
SGLang reads before it builds the model.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.config import PrecisionConfig
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.attention.kda import KDA
from torchtitan.models.common.attention.linear_attention import LinearAttention
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.rl.generator.engine import ModelStateDictLoadMode
from torchtitan.rl.generator.model import get_attention_dimensions
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig

logger = logging.getLogger(__name__)

# The HF ``architectures`` entry SGLang's ModelRegistry resolves to the model class.
TORCHTITAN_ARCHITECTURE = "TorchTitanForCausalLM"

# ``ServerArgs.model_config_parser`` value selecting the TorchTitan config parser.
TORCHTITAN_CONFIG_PARSER = "torchtitan"

# SGLang caps a request at context_len - 1 tokens and rejects prompts of
# context_len - 6 tokens or more (max_req_len and max_req_input_len in its
# TpModelWorker). SGLangEngine sets SGLang's context length this many tokens above
# the model's max_context_length, so SGLang accepts the prompts vLLM accepts (up to
# max_context_length - 1 tokens), and caps each request's output itself.
CONTEXT_LENGTH_MARGIN = 6


def _model_config_to_hf_config_dict(cfg: Decoder.Config) -> dict[str, Any]:
    """Build the HF-shaped config dict SGLang reads before it builds the model.

    SGLang sizes the KV pool from the attention head counts, head dim and layer count,
    and the logits buffers from the vocabulary size.
    """
    attn = cfg.first_full_attention
    if attn is None:
        raise ValueError(
            f"Model config {type(cfg).__qualname__} has no full attention layer."
        )
    n_heads, n_kv_heads, head_dim, value_head_dim = get_attention_dimensions(
        attn, cfg.dim
    )
    # SGLang sizes one K/V row shape for all softmax attention layers.
    kv_shapes = {
        get_attention_dimensions(layer.attention, cfg.dim)[1:]
        for layer in cfg.layers
        if not isinstance(layer.attention, LinearAttention.Config)
    }
    if len(kv_shapes) > 1:
        raise ValueError(
            "The SGLang engine needs one (n_kv_heads, head_dim, value_head_dim) for "
            f"all softmax attention layers, got {sorted(kv_shapes)}"
        )
    return {
        "architectures": [TORCHTITAN_ARCHITECTURE],
        "model_type": "torchtitan",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.dim,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "v_head_dim": value_head_dim,
        "num_hidden_layers": len(cfg.layers),
        # SGLang rejects a context length above this.
        "max_position_embeddings": cfg.max_context_length + CONTEXT_LENGTH_MARGIN,
        # The wrapper builds and ties the TorchTitan model itself.
        "tie_word_embeddings": False,
        # Requests pass their stop token ids; the model config does not know the
        # tokenizer's EOS.
        "bos_token_id": None,
        "eos_token_id": None,
    }


def _linear_attention_config_kwargs(
    cfg: Decoder.Config, attention_cls: type, dimension_fields: dict[str, str]
) -> dict[str, Any] | None:
    """The linear attention config fields of a model's ``attention_cls`` layers, or
    None without any; SGLang sizes one state slot shape for all of them.

    Args:
        dimension_fields: The HF-shaped config field of each layer config field.
    """
    layers = {
        layer_id: layer.attention
        for layer_id, layer in enumerate(cfg.layers)
        if isinstance(layer.attention, attention_cls.Config)
    }
    if not layers:
        return None
    dimensions = {
        tuple(getattr(attention, field) for field in dimension_fields.values())
        for attention in layers.values()
    }
    if len(dimensions) != 1:
        raise ValueError(
            f"All {attention_cls.__name__} layers must have the same dimensions, "
            f"got {dimensions}"
        )
    (values,) = dimensions
    return dict(linear_layer_ids=sorted(layers), **dict(zip(dimension_fields, values)))


def _patch_hybrid_full_attention_v_head_dim() -> None:
    """Build the full attention KV pool of TorchTitan's hybrid linear attention models
    with the model's V head dim, which MLA's per-head K/V (Kimi K3) make differ from
    K's.

    TODO(https://github.com/sgl-project/sglang/issues/48461): SGLang's
    HybridLinearKVPool builds its MHATokenToKVPool without ``v_head_dim`` (V rows of
    K's head dim), though its pool sizing counts it.
    """
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    original = KVCacheConfigurator._hybrid_full_attention_pool_class

    def _hybrid_full_attention_pool_class(self, **kwargs):
        pool_class = original(self, **kwargs)
        model_config = self.model_config
        if (
            model_config.hf_config.architectures != [TORCHTITAN_ARCHITECTURE]
            or self.use_mla_backend
            or model_config.v_head_dim == model_config.head_dim
        ):
            return pool_class
        return functools.partial(pool_class, v_head_dim=model_config.v_head_dim)

    KVCacheConfigurator._hybrid_full_attention_pool_class = (
        _hybrid_full_attention_pool_class
    )


def _patch_page_major_attention_backend_allow_list() -> None:
    """Let ``TorchTitanVarlenAttnBackend`` run on SGLang's unified memory
    (``enable_unified_memory``), whose per-layer K/V caches are views with a page
    stride of the whole entry.

    SGLang accepts only backends it audited for such views, by name. The TorchTitan
    backend is SGLang's FlashAttention backend with PyTorch's varlen FlashAttention
    kernel (FA3 or FA4), which reads that stride, so check it as ``fa3``.

    TODO(https://github.com/sgl-project/sglang/pull/49681): register the backend
    with ``page_major_kv_layout=True`` and drop this patch once the pinned SGLang
    has that PR.
    """
    from sglang.srt.arg_groups import kv_cache_hook

    from torchtitan.rl.generator.sglang.attention.attention import (
        TORCHTITAN_VARLEN_ATTENTION_BACKEND,
    )

    original = kv_cache_hook.handle_page_major_kv_layout
    backends_of = kv_cache_hook.attention_backends_of

    def handle_page_major_kv_layout(server_args: Any) -> None:
        kv_cache_hook.attention_backends_of = lambda cfg: tuple(
            "fa3" if backend == TORCHTITAN_VARLEN_ATTENTION_BACKEND else backend
            for backend in backends_of(cfg)
        )
        try:
            original(server_args)
        finally:
            kv_cache_hook.attention_backends_of = backends_of

    kv_cache_hook.handle_page_major_kv_layout = handle_page_major_kv_layout


def _patch_draft_gdn_attention_backend() -> None:
    """Give an MTP draft's runner TorchTitan's GDN backend instead of SGLang's.

        before: draft runner -> SGLang's GDNAttnBackend over the target's state pool,
                which asserts a [C, W - 1] conv layout; TorchTitan's is [W - 1, C]
        after:  draft runner -> TorchTitanGDNAttnBackend

    SGLang wraps every runner's attention in its model config's hybrid backend
    (``attn_backend_wrapper``), though the draft runs no GDN layer.

    TODO: drop this patch once SGLang builds no linear attention backend for a draft
    runner without linear attention layers, as it already does for NemotronH drafts.
    """
    from sglang.srt.layers.attention import attention_registry
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    from torchtitan.rl.generator.sglang.attention.gdn import TorchTitanGDNAttnBackend

    original = attention_registry._create_linear_attention_backend

    def _create_linear_attention_backend(runner, fallback):
        if runner.is_draft_worker and fallback is GDNAttnBackend:
            fallback = TorchTitanGDNAttnBackend
        return original(runner, fallback)

    attention_registry._create_linear_attention_backend = (
        _create_linear_attention_backend
    )


def _patch_replayssm_gate() -> None:
    """Let SGLang's ReplaySSM verify (``enable_linear_replayssm_spec``) run on
    TorchTitan's GDN layers.

        before: hybrid_gdn_config(TorchTitanGDNConfig) -> None: SGLang's memory sizing
                and state pool drop the flag without a word
        after:  hybrid_gdn_config(TorchTitanGDNConfig) -> the config

    Replaces the name in ``kv_cache_configurator`` only, where every use is gated on
    the flag or runs on NPU; the attention backend reads its own copy. So a run
    without the flag is unchanged.

    TODO: drop this patch once SGLang's ReplaySSM gate accepts linear attention configs
    registered with ``register_linear_attn_model``.
    """
    from sglang.srt.mem_cache import kv_cache_configurator

    from torchtitan.rl.generator.sglang.attention.gdn import TorchTitanGDNConfig

    original = kv_cache_configurator.hybrid_gdn_config

    def hybrid_gdn_config(model_config):
        text_config = model_config.hf_config.get_text_config()
        if isinstance(text_config, TorchTitanGDNConfig):
            return text_config
        return original(model_config)

    kv_cache_configurator.hybrid_gdn_config = hybrid_gdn_config


def _patch_unified_replayssm_rings() -> None:
    """Give the unified pool's GDN state view one ReplaySSM ring per request row, as
    SGLang's separate state pool (``MambaPool``) builds them.

        before: state view: conv, temporal (in the unified pool) + per-draft SSM scratch
                [layers, R + 1, k + 1, HV, V, K] (61 GiB on Qwen3.5-27B at R = 108, k = 3)
        after:  state view: conv, temporal (in the unified pool) + per-draft conv windows
                + rings d, k, g, d and k low parts [layers, R + 1, ...] + ring cursors [R + 1]

    R = SGLang's running cap. The rings are a running request's scratch: a cached state is
    a full snapshot, since the commit after verify folds the ring at each track row.

    TODO: drop this patch once the pinned SGLang has rings in the unified pool's state
    view (SGLang main faa190e24a does: mem_cache/kv/layout/state.py:291-317).
    """
    import msgspec
    import torch
    from sglang.srt.mem_cache.kv import build
    from sglang.srt.mem_cache.memory_pool import MambaPool
    from sglang.srt.runtime_context import get_exec

    original = build._build_state_storage

    def _build_state_storage(plan, arena, ctx):
        mamba_exec = get_exec().mamba
        num_draft_tokens = ctx.speculative_num_draft_tokens
        if num_draft_tokens is None or not mamba_exec.enable_linear_replayssm_spec:
            return original(plan, arena, ctx)

        # The view without speculative buffers: conv and temporal states in the pool only.
        storage = original(
            plan, arena, msgspec.structs.replace(ctx, speculative_num_draft_tokens=None)
        )
        pool = storage.pool
        conv_states, temporal = pool.mamba_cache.conv, pool.mamba_cache.temporal
        num_layers = temporal.shape[0]
        num_value_heads, value_dim, key_dim = temporal.shape[2:]
        num_key_heads = ctx.state_cache_params.shape.num_k_heads_per_tp
        num_rows = ctx.max_num_reqs + 1
        ring_len = mamba_exec.linear_replayssm_cache_len
        ring_dtype = conv_states[0].dtype

        def zeros(*shape, dtype=ring_dtype):
            return torch.zeros(shape, dtype=dtype, device=temporal.device)

        # Per-draft conv windows, dense: TorchTitanGDNConfig turns off their dedup.
        intermediate_conv_window = [
            zeros(
                num_layers,
                num_rows,
                num_draft_tokens,
                *conv.shape[2:],
                dtype=conv.dtype,
            )
            for conv in conv_states
        ]
        # Compact d / k records in the activation dtype with their low parts, and fp32 log
        # gates, as MambaPool's GDN rings under enable_linear_replayssm_spec.
        rings = dict(
            replayssm_d=zeros(
                num_layers, num_rows, num_value_heads, ring_len, value_dim
            ),
            replayssm_k=zeros(num_layers, num_rows, num_key_heads, ring_len, key_dim),
            replayssm_g=zeros(
                num_layers, num_rows, num_value_heads, ring_len, dtype=torch.float32
            ),
        )
        if ring_dtype != torch.float32:
            rings["replayssm_rawv"] = torch.zeros_like(rings["replayssm_d"])
            rings["replayssm_rawk"] = torch.zeros_like(rings["replayssm_k"])

        pool.mamba_cache = MambaPool.SpeculativeState(
            conv=list(conv_states),
            temporal=temporal,
            intermediate_ssm=None,
            intermediate_conv_window=intermediate_conv_window,
            **rings,
        )
        pool.enable_linear_replayssm_spec = True
        pool.linear_replayssm_cache_len = ring_len
        pool.replayssm_spec_write_pos = zeros(num_rows, dtype=torch.int32)
        pool.replayssm_cache_base = zeros(num_rows, dtype=torch.int32)
        pool.replayssm_is_flush = zeros(num_rows, dtype=torch.int8)
        return storage

    build._build_state_storage = _build_state_storage


def _patch_replayssm_commit_slot_ids() -> None:
    """Make the ReplaySSM commit after a verify step write the unified pool's slots that the
    verify read.

        before: the commit folds rings into the request table's virtual slot ids
        after:  into the physical slots they name, as the verify's metadata translates them
                (``MambaAttnBackendBase._forward_metadata``)

    A unified pool moves state entries as it compacts, so a virtual id can name another
    request's slot. The separate state pool's ids are physical: no change there.

    TODO: drop this patch once the pinned SGLang commits to the verify's resolved slots
    (SGLang main faa190e24a does: speculative/spec_utils.py:1316-1328).
    """
    from sglang.srt.speculative import eagle_worker_common, spec_utils

    original = spec_utils.commit_mamba_states_after_verify

    def commit_mamba_states_after_verify(target_worker, batch, *args, **kwargs):
        model_runner = target_worker.model_runner
        translate = (
            model_runner.attn_backend.linear_attn_backend._translate_mamba_indices
        )
        request_table = model_runner.req_to_token_pool
        get_mamba_indices = request_table.get_mamba_indices
        virtual_track_indices = batch.mamba_track_indices
        request_table.get_mamba_indices = lambda rows: translate(
            get_mamba_indices(rows)
        )
        if virtual_track_indices is not None:
            batch.mamba_track_indices = translate(virtual_track_indices)
        try:
            return original(target_worker, batch, *args, **kwargs)
        finally:
            del request_table.get_mamba_indices
            batch.mamba_track_indices = virtual_track_indices

    spec_utils.commit_mamba_states_after_verify = commit_mamba_states_after_verify
    # Imported by name at module import.
    eagle_worker_common.commit_mamba_states_after_verify = (
        commit_mamba_states_after_verify
    )


def _patch_hicache_packed_fused_draft() -> None:
    """Let HiCache back up an MTP draft's KV on a GDN model's unified pool.

        before: unified memory + EAGLE + HiCache asserts; with HiCache on, sizing keeps
                the draft's KV out of the unified pool's token entries, and then refuses
                to start; a draft with its KV there (a fused draft) gets SGLang's FUSED
                plan, which backs up no draft KV and raises off DFLASH hybrid
                sliding-window models
        after:  for a target with a state sub-pool, the draft's KV is fused at sizing, and
                the draft gets the PACKED plan: its KV
                is one more layer of the target's per-layer host pool, as with SGLang's
                separate pools (Qwen3.5-27B logs "packed MTP KV layers:
                target_layers=16, draft_layers=1")

    SGLang's FUSED plan relies on host pools that copy whole token entries, draft KV
    included; a pool with a state sub-pool gets the per-layer host pool instead
    (``kv.memory.host.page_envelope_pair``). A packed draft's host load reuses the
    target's controller ids without their translation to the unified pool's rows, so this
    also gives the load that translation.

    TODO: drop this patch once SGLang backs up a fused draft on pools with a state
    sub-pool (SGLang main faa190e24a still asserts: arg_groups/kv_cache_hook.py:791-799).
    """
    from sglang.srt.arg_groups import kv_cache_hook
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )
    from sglang.srt.mem_cache.kv.router import STATE_PART
    from sglang.srt.runtime_context import get_memory
    from sglang.srt.speculative import base_spec_worker

    # ======== The server args check ========
    original_hook = kv_cache_hook.handle_unified_memory_pool

    class _WithoutHiCache:
        """A server args view that reads HiCache as off."""

        def __init__(self, view):
            self._view = view

        def __getattr__(self, name):
            if name == "enable_hierarchical_cache":
                return False
            return getattr(self._view, name)

    def handle_unified_memory_pool(server_args):
        cfg = kv_cache_hook.resolving_view(server_args)
        packs_draft = (
            cfg.enable_unified_memory
            and cfg.enable_hierarchical_cache
            and cfg.speculative_algorithm in ("EAGLE", "EAGLE3")
            and kv_cache_hook.mambaish_config(
                kv_cache_hook.model_config_of(server_args)
            )
            is not None
        )
        if not packs_draft:
            return original_hook(server_args)
        # HiCache is read by that one assert only.
        resolving_view = kv_cache_hook.resolving_view
        kv_cache_hook.resolving_view = lambda args: _WithoutHiCache(
            resolving_view(args)
        )
        try:
            return original_hook(server_args)
        finally:
            kv_cache_hook.resolving_view = resolving_view

    kv_cache_hook.handle_unified_memory_pool = handle_unified_memory_pool

    # ======== The sizing check, which keeps any draft but DFLASH's out of the pool ========
    original_validate = hybrid_pool_assembler.validate_fused_hicache_draft

    def validate_fused_hicache_draft(
        *, target_config=None, draft_device_pools=None, tree_cache=None
    ):
        # Only the sizing step passes the target alone; the plan below packs a NEXTN draft.
        sizes_packed_draft = (
            target_config is not None
            and draft_device_pools is None
            and tree_cache is None
            and target_config.mambaish_config is not None
            and target_config.spec_algorithm.is_eagle()
            and not target_config.spec_algorithm.is_eagle3()
        )
        if sizes_packed_draft:
            return
        original_validate(
            target_config=target_config,
            draft_device_pools=draft_device_pools,
            tree_cache=tree_cache,
        )

    # Imported by name at call time.
    hybrid_pool_assembler.validate_fused_hicache_draft = validate_fused_hicache_draft

    # ======== The draft's HiCache plan ========
    original_plan = base_spec_worker.BaseSpecWorker._build_hicache_draft_plan

    def _build_hicache_draft_plan(self):
        target_runner = self.target_worker.model_runner
        draft_runners = self._draft_model_runners()
        packs_fused_draft = (
            get_memory().enable_hierarchical_cache
            and bool(draft_runners)
            and all(runner.runner_ids.is_fused_draft for runner in draft_runners)
            and target_runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
            is not None
            and base_spec_worker._can_pack_hicache_mtp(
                target_runner.spec_algorithm, draft_runners
            )
        )
        if not packs_fused_draft:
            return original_plan(self)
        target_runner.mtp_draft_device_pools = tuple(
            runner.token_to_kv_pool for runner in draft_runners
        )
        # The draft has no GDN layers, so no state of its own to back up.
        target_runner.mtp_draft_mamba_pools = ()
        return base_spec_worker.HiCacheDraftPlan(
            mode=base_spec_worker.HiCacheDraftMode.PACKED,
            device_pools=target_runner.mtp_draft_device_pools,
        )

    base_spec_worker.BaseSpecWorker._build_hicache_draft_plan = (
        _build_hicache_draft_plan
    )

    # ======== The packed draft's host loads ========
    original_load_transfers = HybridCacheController._l2_load_transfers

    def _l2_load_transfers(self, *args, **kwargs):
        transfers = original_load_transfers(self, *args, **kwargs)
        translate_by_host_pool = {
            id(transfer.host_pool): transfer.device_translate
            for transfer in transfers
            if not transfer.is_draft
        }
        return [
            transfer._replace(
                device_translate=translate_by_host_pool[id(transfer.host_pool)]
            )
            if transfer.is_draft and transfer.device_translate is None
            else transfer
            for transfer in transfers
        ]

    HybridCacheController._l2_load_transfers = _l2_load_transfers


def register_to_sglang(
    model_config: Decoder.Config,
    *,
    parallelism: InferenceParallelismConfig,
    precision: PrecisionConfig,
    checkpointer_config: CheckpointManager.Config | None,
    dist_moe_runtime: DistMoeRuntime.Config | None,
    model_state_dict_load_mode: ModelStateDictLoadMode,
    hf_assets_path: str,
) -> None:
    """Register the TorchTitan model class, config parser and attention backend with SGLang.

    Call before building SGLang's scheduler. Registers:

      1. A dynamic ``SGLangModelWrapper`` subclass under ``TORCHTITAN_ARCHITECTURE`` in
         SGLang's ``ModelRegistry``; it closes over the arguments below.
      2. A config parser under ``TORCHTITAN_CONFIG_PARSER`` that builds the HF-shaped
         config from ``model_config`` instead of reading ``config.json``: a
         ``TorchTitanGDNConfig`` for models with GDN layers, and a
         ``TorchTitanKDAConfig`` for models with KDA layers. An MTP draft's parse
         goes to SGLang's HF parser.
      3. ``TorchTitanVarlenAttnBackend`` under ``TORCHTITAN_VARLEN_ATTENTION_BACKEND``,
         also as a backend SGLang's deterministic mode accepts with its radix cache.
      4. ``TorchTitanGDNAttnBackend`` and ``TorchTitanKDAAttnBackend`` as the linear
         attention backends of ``TorchTitanGDNConfig`` and ``TorchTitanKDAConfig``
         models, with SGLang's radix cache of their states.

    Args:
        model_config: The generator's model config.
        parallelism: The generator's parallelism.
        precision: The trainer's dtypes, which the model mirrors.
        checkpointer_config: Initial-weight loader; None when weights arrive through
            model state dict loads.
        dist_moe_runtime: The runtime of the model's Dist-MoE experts, if any (see
            ``build_dist_moe_runtime``).
        model_state_dict_load_mode: See ``ModelStateDictLoader``.
        hf_assets_path: See ``ModelStateDictLoader``.
    """
    from sglang.srt.configs.model_config_parser_registry import (
        get_model_config_parser,
        ModelConfigParserBase,
        register_model_config_parser,
    )
    from sglang.srt.layers.attention.attention_registry import (
        ATTENTION_BACKENDS,
        register_attention_backend,
    )
    from sglang.srt.models.registry import ModelRegistry
    from transformers import PretrainedConfig

    from torchtitan.rl.generator.sglang.attention.attention import (
        TORCHTITAN_VARLEN_ATTENTION_BACKEND,
        TorchTitanVarlenAttnBackend,
    )
    from torchtitan.rl.generator.sglang.attention.gdn import (
        TorchTitanGDNAttnBackend,
        TorchTitanGDNConfig,
    )
    from torchtitan.rl.generator.sglang.attention.kda import (
        TorchTitanKDAAttnBackend,
        TorchTitanKDAConfig,
    )
    from torchtitan.rl.generator.sglang.model_wrapper import SGLangModelWrapper

    class TorchTitanForCausalLM(SGLangModelWrapper):
        def __init__(self, *, config, quant_config=None, **kwargs):
            if quant_config is not None:
                raise ValueError("SGLang quantization is not supported")
            super().__init__(
                hf_config=config,
                model_config=model_config,
                parallelism=parallelism,
                precision=precision,
                checkpointer_config=checkpointer_config,
                dist_moe_runtime=dist_moe_runtime,
                model_state_dict_load_mode=model_state_dict_load_mode,
                hf_assets_path=hf_assets_path,
            )

    # TODO(https://github.com/sgl-project/sglang/issues/48475): SGLang registers models
    # by importing packages (ModelRegistry.register(package_name)); write the dict
    # directly to register a class built at runtime.
    ModelRegistry.models[TORCHTITAN_ARCHITECTURE] = TorchTitanForCausalLM

    gdn_kwargs = _linear_attention_config_kwargs(
        model_config,
        GDN,
        {
            "num_k_heads": "n_key_heads",
            "num_v_heads": "n_heads",
            "head_k_dim": "key_head_dim",
            "head_v_dim": "value_head_dim",
            "conv_kernel_size": "conv_kernel_size",
        },
    )
    kda_kwargs = _linear_attention_config_kwargs(
        model_config,
        KDA,
        {
            "kda_num_heads": "n_heads",
            "kda_head_dim": "head_dim",
            "conv_kernel_size": "conv_kernel_size",
        },
    )
    if gdn_kwargs is not None and kda_kwargs is not None:
        raise ValueError(
            "The SGLang engine does not support models with both GDN and KDA layers"
        )

    @register_model_config_parser(TORCHTITAN_CONFIG_PARSER)
    class TorchTitanConfigParser(ModelConfigParserBase):
        def parse(self, model, trust_remote_code, revision=None, **kwargs):
            if "_configuration_file" in kwargs:
                # Only an MTP draft's parse carries a config file (SGLangEngine sets
                # decrypted_draft_config_file): the draft is SGLang's own model class.
                # TODO: drop this branch once SGLang can give a draft its own config
                # parser; the pinned SGLang uses the target's parser for both.
                draft_config = get_model_config_parser("hf").parse(
                    model, trust_remote_code, revision=revision, **kwargs
                )
                # SGLang rejects a draft whose max_position_embeddings is below the
                # target's context, which is CONTEXT_LENGTH_MARGIN tokens longer than
                # max_context_length: a checkpoint's own limit (e.g. 262,144) is too short.
                draft_text_config = draft_config.get_text_config()
                draft_text_config.max_position_embeddings = max(
                    draft_text_config.max_position_embeddings,
                    model_config.max_context_length + CONTEXT_LENGTH_MARGIN,
                )
                return draft_config
            config_dict = _model_config_to_hf_config_dict(model_config)
            if gdn_kwargs is not None:
                return TorchTitanGDNConfig(
                    **config_dict, **gdn_kwargs, conv_state_dtype=precision.param_dtype
                )
            if kda_kwargs is not None:
                return TorchTitanKDAConfig(
                    **config_dict, **kda_kwargs, conv_state_dtype=precision.param_dtype
                )
            return PretrainedConfig.from_dict(config_dict)

    if TORCHTITAN_VARLEN_ATTENTION_BACKEND not in ATTENTION_BACKENDS:
        from sglang.srt.arg_groups.choices import (
            add_attention_backend_choices,
            add_deterministic_attention_backend_choices,
            add_radix_supported_deterministic_attention_backend_choices,
        )

        add_attention_backend_choices([TORCHTITAN_VARLEN_ATTENTION_BACKEND])
        # The engine turns on SGLang's deterministic mode for seeded sampling only;
        # batch invariance, prefix caching included, is DebugConfig.batch_invariant's,
        # with the trainer's kernel configuration. Keep the radix cache in that mode.
        add_deterministic_attention_backend_choices(
            [TORCHTITAN_VARLEN_ATTENTION_BACKEND]
        )
        add_radix_supported_deterministic_attention_backend_choices(
            [TORCHTITAN_VARLEN_ATTENTION_BACKEND]
        )
        register_attention_backend(TORCHTITAN_VARLEN_ATTENTION_BACKEND)(
            TorchTitanVarlenAttnBackend
        )
        from sglang.srt.configs.linear_attn_model_registry import (
            LinearAttnModelSpec,
            register_linear_attn_model,
        )

        _patch_hybrid_full_attention_v_head_dim()
        _patch_page_major_attention_backend_allow_list()
        _patch_draft_gdn_attention_backend()
        _patch_replayssm_gate()
        _patch_unified_replayssm_rings()
        _patch_replayssm_commit_slot_ids()
        _patch_hicache_packed_fused_draft()
        # SGLang's extra_buffer mamba radix cache strategy keeps overlap scheduling
        # and snapshots each request's state at chunk boundaries mid-prompt, into the
        # track slots the backends fill (TorchTitanLinearAttnBackend).
        for config_class, backend_class in (
            (TorchTitanGDNConfig, TorchTitanGDNAttnBackend),
            (TorchTitanKDAConfig, TorchTitanKDAAttnBackend),
        ):
            register_linear_attn_model(
                LinearAttnModelSpec(
                    config_class=config_class,
                    backend_class_name=(
                        f"{backend_class.__module__}.{backend_class.__qualname__}"
                    ),
                    uses_mamba_radix_cache=True,
                    support_mamba_cache=True,
                    support_mamba_cache_extra_buffer=True,
                )
            )

    logger.info(
        f"Registered {TORCHTITAN_ARCHITECTURE} + config parser "
        f"{TORCHTITAN_CONFIG_PARSER!r} + attention backend "
        f"{TORCHTITAN_VARLEN_ATTENTION_BACKEND!r} with SGLang "
        f"(model={type(model_config).__qualname__})"
    )
