# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import types
from typing import Optional, Tuple

import torch
from flash_attn import flash_attn_varlen_func
from transformers.cache_utils import Cache
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention


def _varlen_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    bsz, q_len, _ = hidden_states.size()
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    if isinstance(self, Qwen3Attention):
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    else:
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

    dropout_rate = self.attention_dropout if self.training else 0.0

    use_varlen = (
        past_key_values is not None
        and getattr(past_key_values, "pruned", False)
        and hasattr(past_key_values, "prepare")
    )

    if use_varlen:
        query_states_prep, key_states_prep, value_states_prep, info = past_key_values.prepare(
            query_states, key_states, value_states, self.layer_idx
        )

        target_dtype = torch.bfloat16
        query_states_prep = query_states_prep.to(target_dtype)
        key_states_prep = key_states_prep.to(target_dtype)
        value_states_prep = value_states_prep.to(target_dtype)

        attn_output = flash_attn_varlen_func(
            query_states_prep,
            key_states_prep,
            value_states_prep,
            cu_seqlens_q=info["cu_len_q"],
            cu_seqlens_k=info["cu_len_k"],
            max_seqlen_q=info["max_len_q"],
            max_seqlen_k=info["max_len_k"],
            dropout_p=dropout_rate,
            causal=True,
        )

        num_key_value_heads = past_key_values.n_heads_kv
        num_key_value_groups = past_key_values.n_group_kv
        attn_output = attn_output.view(bsz, num_key_value_heads, q_len, num_key_value_groups, self.head_dim).transpose(
            1, 2
        )
    else:
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        attn_output = _flash_attention_forward(
            query_states,
            key_states,
            value_states,
            None,
            q_len,
            dropout=dropout_rate,
            sliding_window=getattr(self, "sliding_window", None),
            is_causal=getattr(self, "is_causal", True),
        )

    attn_output = attn_output.contiguous().view(bsz, q_len, -1)
    attn_output = self.o_proj(attn_output)

    return attn_output, None


def patch_model_attention(model):
    """
    Patch all attention modules in a model to support varlen FlashAttention.

    Parameters
    ----------
    model : PreTrainedModel
        The model to patch

    Returns
    -------
    list
        List of original forward methods for restoration
    """
    original_forwards = []

    for layer in model.model.layers:
        attn_module = layer.self_attn
        original_forwards.append(attn_module.forward)
        attn_module.forward = types.MethodType(_varlen_attention_forward, attn_module)

    return original_forwards


def restore_model_attention(model, original_forwards):
    """
    Restore original attention forward methods.

    Parameters
    ----------
    model : PreTrainedModel
        The model to restore
    original_forwards : list
        List of original forward methods
    """
    for layer, orig_forward in zip(model.model.layers, original_forwards):
        layer.self_attn.forward = orig_forward
