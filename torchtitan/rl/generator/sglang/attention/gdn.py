# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan's Gated DeltaNet inside SGLang (see ``linear_attention.py``).

Legend: T = tokens of the step, C = rank-local q|k|v channels, H = value heads,
V = value head dim, W = conv kernel size (all rank-local under TP).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    gdn_replayssm_spec_decode,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.layers.attention.linear.utils import (
    build_verify_intermediate_state_indices,
    select_verify_intermediate_state_indices,
)
from sglang.srt.runtime_context import get_parallel, linear_attn_tp_size

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.models.common.attention import InnerAttention
from torchtitan.models.common.attn_gym import causal_conv1d_decode, recurrent_gdn_decode
from torchtitan.rl.generator.attention.gdn import paged_gdn
from torchtitan.rl.generator.sglang.attention.linear_attention import (
    linear_attention_weights,
    run_linear_attention,
    SGLangRadixLinearAttention,
    TorchTitanLinearAttentionConfig,
    TorchTitanLinearAttnBackend,
)


class TorchTitanGDNConfig(TorchTitanLinearAttentionConfig):
    """``TorchTitanLinearAttentionConfig`` of a model with GDN layers.

    Args:
        num_k_heads, num_v_heads, head_k_dim, head_v_dim: The GDN layers' dimensions
            (global head counts), shared by every GDN layer.
    """

    def __init__(
        self,
        *,
        num_k_heads: int = 0,
        num_v_heads: int = 0,
        head_k_dim: int = 0,
        head_v_dim: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim

    @property
    def mamba2_cache_params(self) -> Mamba2CacheParams:
        shape = Mamba2StateShape.create(
            tp_world_size=linear_attn_tp_size(),
            intermediate_size=self.num_v_heads * self.head_v_dim,
            n_groups=self.num_k_heads,
            num_heads=self.num_v_heads,
            head_dim=self.head_v_dim,
            state_size=self.head_k_dim,
            conv_kernel=self.conv_kernel_size,
        )
        # Attention Gym's convolution keeps each slot's history as [W - 1, C] with
        # contiguous channels; SGLang's GDN keeps [C, W - 1]. SGLang's deduplicated
        # conv window buffers (speculative decoding) need the window axis last.
        (conv_shape,) = shape.conv
        shape = dataclasses.replace(
            shape, conv=[conv_shape[::-1]], disable_conv_window_dedup=True
        )
        return Mamba2CacheParams(
            shape=shape,
            layers=self.linear_layer_ids,
            # The kernels advance a float32 recurrent state: rounding it through
            # bfloat16 after every decode token would differ from one prefill call.
            dtype=Mamba2StateDType(
                conv=getattr(torch, self.conv_state_dtype), temporal=torch.float32
            ),
        )


class TorchTitanGDNAttnBackend(TorchTitanLinearAttnBackend):
    """SGLang's linear attention backend for TorchTitan's GDN layers."""

    def __init__(self, model_runner) -> None:
        super().__init__(model_runner)
        # Request i of a verify batch keeps its per-draft states in scratch row i.
        self.verify_scratch_rows = build_verify_intermediate_state_indices(
            self.req_to_token_pool.size, model_runner.device
        )

    def forward_decode(
        self,
        layer: SGLangRadixLinearAttention,
        forward_batch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """One token per request; returns ``(1, T, H, V)``."""
        conv_weight_CW, A_log_H, dt_bias_H = linear_attention_weights(layer)
        layer_cache = self.state_layer_cache(layer.layer_id)
        state_indices = self.forward_metadata.mamba_cache_indices.to(torch.int32)
        conv_output_TC = causal_conv1d_decode(
            mixed_qkv,
            conv_weight_CW,
            layer_cache.conv[0],
            activation="silu",
            state_indices=state_indices,
        )
        if is_in_batch_invariant_mode():
            # The trainer's sequential scan, as a prefill of one token per row. Every
            # row is its own sequence, as SGLang's offsets leave the rows padding a
            # batch to a CUDA graph's size out; their null slot zeroes them.
            num_rows = mixed_qkv.shape[0]
            output = paged_gdn(
                conv_output_TC,
                a,
                b,
                A_log_H,
                dt_bias_H,
                layer_cache.temporal,
                cu_seqlens=torch.arange(
                    num_rows + 1, dtype=torch.int32, device=mixed_qkv.device
                ),
                state_indices=state_indices,
                has_initial_state=torch.ones_like(state_indices, dtype=torch.bool),
                num_k_heads=layer.num_k_heads,
                head_k_dim=layer.head_k_dim,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
            ).unsqueeze(0)
        else:
            output = recurrent_gdn_decode(
                conv_output_TC,
                a.unsqueeze(0),
                b.unsqueeze(0),
                A_log_H,
                dt_bias_H,
                layer_cache.temporal,
                state_indices,
                scale=layer.head_k_dim**-0.5,
            )
        # SGLang's extra_buffer prefix cache: copy the states of the requests at a
        # tracked position into their track slots, once, after the last layer.
        self._track_mamba_state_decode(
            forward_batch,
            layer_cache.conv[0],
            layer_cache.temporal,
            self.forward_metadata.mamba_cache_indices,
            layer_id=layer.layer_id,
        )
        return output

    def forward_extend(
        self,
        layer: SGLangRadixLinearAttention,
        forward_batch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Each request's new tokens, resuming the state of its cached prefix; returns
        ``(1, T, H, V)``."""
        if forward_batch.forward_mode.is_target_verify():
            return self._forward_target_verify(layer, forward_batch, mixed_qkv, a, b)

        conv_weight_CW, A_log_H, dt_bias_H = linear_attention_weights(layer)
        layer_cache = self.state_layer_cache(layer.layer_id)
        checkpoints = self.track_extend_states(
            forward_batch, mixed_qkv, layer_cache.conv[0]
        )
        (
            conv_output_1TC,
            state_indices,
            cu_seqlens,
            has_initial_state,
        ) = self.convolve_extend(
            forward_batch, mixed_qkv, conv_weight_CW, layer_cache.conv[0]
        )
        return paged_gdn(
            conv_output_1TC[0],
            a,
            b,
            A_log_H,
            dt_bias_H,
            layer_cache.temporal,
            cu_seqlens=cu_seqlens,
            state_indices=state_indices,
            has_initial_state=has_initial_state,
            num_k_heads=layer.num_k_heads,
            head_k_dim=layer.head_k_dim,
            num_v_heads=layer.num_v_heads,
            head_v_dim=layer.head_v_dim,
            **checkpoints,
        ).unsqueeze(0)

    def _forward_target_verify(
        self,
        layer: SGLangRadixLinearAttention,
        forward_batch,
        mixed_qkv_TC: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """Verify rows of an MTP step: each request's token and its drafts, from the
        request's state; returns ``(1, T, H, V)``.

        The request's slot stays as it is. The conv history and recurrent state after
        each row token go to the request's scratch row; SGLang then copies the ones
        after the last accepted token into the slot (``update_mamba_state_after_mtp_verify``):

            slot: state after x                 verify rows x, d1, d2, d3
            scratch: states after x, d1, d2, d3 -> d1 accepted, d2 rejected
            slot: state after d1 (scratch step 1)

        SGLang's own verify kernels run here, as in its GDN backend; Attention Gym has
        no verify kernels.
        """
        conv_weight_CW, A_log_H, dt_bias_H = linear_attention_weights(layer)
        layer_cache = self.state_layer_cache(layer.layer_id)
        state_indices = self.forward_metadata.mamba_cache_indices
        num_tokens = mixed_qkv_TC.shape[0]
        num_row_tokens = forward_batch.spec_info.draft_token_num
        num_requests = num_tokens // num_row_tokens
        scratch_rows = select_verify_intermediate_state_indices(
            self.verify_scratch_rows,
            forward_batch.req_pool_indices,
            state_indices[:num_requests] >= 0,
            self.req_to_token_pool.size,
        )[:num_requests]

        # ======== Convolution ========
        # SGLang's kernel takes [C, W - 1] conv histories with contiguous channels:
        # transposed views of the pool's [W - 1, C].
        convolved_BCJ = causal_conv1d_update(
            mixed_qkv_TC.view(num_requests, num_row_tokens, -1).transpose(1, 2),
            layer_cache.conv[0].transpose(-1, -2),
            conv_weight_CW,
            None,
            "silu",
            conv_state_indices=state_indices[:num_requests],
            intermediate_conv_window=layer_cache.intermediate_conv_window[0].transpose(
                -1, -2
            ),
            intermediate_state_indices=scratch_rows,
        )
        convolved_TC = convolved_BCJ.transpose(1, 2).reshape(num_tokens, -1)

        # ======== Recurrence ========
        query, key, value = torch.split(
            convolved_TC,
            [
                layer.num_q_heads * layer.head_q_dim,
                layer.num_k_heads * layer.head_k_dim,
                layer.num_v_heads * layer.head_v_dim,
            ],
            dim=-1,
        )
        if layer_cache.replayssm_d is not None:
            # SGLang's enable_linear_replayssm_spec: the slot's state stays a frozen
            # checkpoint plus a ring of accepted (d, k, g) records, which SGLang's
            # commit advances and folds; no per-draft states.
            output_THV = value.new_empty(
                num_tokens, layer.num_v_heads, layer.head_v_dim
            )
            gdn_replayssm_spec_decode(
                q=query.reshape(num_tokens, layer.num_k_heads, layer.head_k_dim),
                k=key.reshape(num_tokens, layer.num_k_heads, layer.head_k_dim),
                v=value.reshape(num_tokens, layer.num_v_heads, layer.head_v_dim),
                a=a.reshape(num_tokens, layer.num_v_heads),
                b=b.reshape(num_tokens, layer.num_v_heads),
                A_log=A_log_H,
                dt_bias=dt_bias_H,
                checkpoint_state=layer_cache.temporal,
                d_cache=layer_cache.replayssm_d,
                k_cache=layer_cache.replayssm_k,
                g_cache=layer_cache.replayssm_g,
                rawv_cache=layer_cache.replayssm_rawv,
                rawk_cache=layer_cache.replayssm_rawk,
                beta_cache=layer_cache.replayssm_beta,
                out=output_THV,
                query_start_loc=self.forward_metadata.query_start_loc,
                ssm_state_indices=state_indices,
                replay_indices=forward_batch.req_pool_indices,
                write_pos=self.state_pool.replayssm_spec_write_pos,
                cache_base=self.state_pool.replayssm_cache_base,
                is_flush=self.state_pool.replayssm_is_flush,
                max_cache_len=layer_cache.replayssm_d.shape[-2],
                max_spec_len=num_row_tokens,
                scale=layer.head_k_dim**-0.5,
                use_qk_l2norm_in_kernel=True,
                null_block_id=-1,
                launch_mode="verify",
            )
            return output_THV.unsqueeze(0)
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log_H,
            a=a,
            dt_bias=dt_bias_H,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=query.view(1, num_tokens, layer.num_q_heads, layer.head_q_dim),
            k=key.view(1, num_tokens, layer.num_k_heads, layer.head_k_dim),
            v=value.view(1, num_tokens, layer.num_v_heads, layer.head_v_dim),
            b=b,
            initial_state_source=layer_cache.temporal,
            initial_state_indices=state_indices,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=self.forward_metadata.query_start_loc,
            disable_state_update=True,
            intermediate_states_buffer=layer_cache.intermediate_ssm,
            intermediate_state_indices=scratch_rows,
            cache_steps=num_row_tokens,
        )


class SGLangInnerGDN(InnerAttention):
    """Adapter from TorchTitan's GDN to SGLang's ``RadixLinearAttention``.

    The enclosing ``GDN`` owns every parameter and passes them in; this module hands
    them with the step's projections to SGLang, whose ``TorchTitanGDNAttnBackend``
    advances the request's state slots. The inputs are head-sharded under TP and may
    end in padding rows (see ``_DecoderBody``), which it skips.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        layer_id: int
        num_k_heads: int
        num_v_heads: int
        head_k_dim: int
        head_v_dim: int
        conv_kernel_size: int

    def __init__(self, config: Config) -> None:
        super().__init__()
        # SGLang's attention TP is torchtitan's TP; under attention DP, SGLang's
        # tp_size is DP x TP.
        tp_size = get_parallel().attn_tp_size
        for name in ("num_k_heads", "num_v_heads"):
            if getattr(config, name) % tp_size != 0:
                raise ValueError(
                    f"{name} ({getattr(config, name)}) must be divisible by "
                    f"tensor_parallel_degree ({tp_size})"
                )
        self.head_k_dim = config.head_k_dim
        self.head_v_dim = config.head_v_dim
        self.conv_kernel_size = config.conv_kernel_size
        self.linear_attention = SGLangRadixLinearAttention(
            layer_id=config.layer_id,
            num_q_heads=config.num_k_heads // tp_size,
            num_k_heads=config.num_k_heads // tp_size,
            num_v_heads=config.num_v_heads // tp_size,
            head_q_dim=config.head_k_dim,
            head_k_dim=config.head_k_dim,
            head_v_dim=config.head_v_dim,
        )

    def forward(
        self,
        mixed_qkv_TC: torch.Tensor,
        a_TH: torch.Tensor,
        b_TH: torch.Tensor,
        conv_q_weight_C1W: torch.Tensor,
        conv_k_weight_C1W: torch.Tensor,
        conv_v_weight_C1W: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_H: torch.Tensor,
        *,
        key_head_dim: int,
        value_head_dim: int,
        attention_metadata: None,
    ) -> torch.Tensor:
        """Run GDN on SGLang's state slots.

        ``A_log_H`` and ``dt_bias_H`` arrive in the trainer's master dtype
        (``preserve_dtype_params``); the kernels take them in float32.

        Returns:
            ``(T, H, V)``, zeros in the padding rows.
        """
        if attention_metadata is not None:
            raise ValueError(
                "SGLangInnerGDN does not take attention_metadata; SGLang manages the "
                "request boundaries and states."
            )
        assert key_head_dim == self.head_k_dim
        assert value_head_dim == self.head_v_dim
        assert conv_q_weight_C1W.shape[-1] == self.conv_kernel_size
        return run_linear_attention(
            self.linear_attention,
            mixed_qkv_TC,
            a_TH,
            b_TH,
            conv_weights=(conv_q_weight_C1W, conv_k_weight_C1W, conv_v_weight_C1W),
            A_log=A_log_H,
            dt_bias=dt_bias_H,
        )
