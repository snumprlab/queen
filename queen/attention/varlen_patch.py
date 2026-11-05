# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Attention patch for KVzip-style head-wise compression using flash_attn_varlen_func.
# Includes fallback to standard attention when flash_attn is not available.

import types
import torch
import torch.nn.functional as F
from typing import Optional, Tuple
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

try:
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
    QWEN3_AVAILABLE = True
except ImportError:
    QWEN3_AVAILABLE = False
    Qwen3Attention = None

try:
    from transformers.modeling_flash_attention_utils import _flash_attention_forward
    FLASH_ATTN_UTILS_AVAILABLE = True
except ImportError:
    FLASH_ATTN_UTILS_AVAILABLE = False
    _flash_attention_forward = None

try:
    from flash_attn import flash_attn_varlen_func
    FLASH_ATTN_AVAILABLE = True
except (ImportError, OSError):
    FLASH_ATTN_AVAILABLE = False
    flash_attn_varlen_func = None


def _attention_fallback(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = True,
) -> torch.Tensor:
    """
    Standard scaled dot-product attention fallback.

    Parameters
    ----------
    query_states : torch.Tensor
        [bsz, n_heads, q_len, head_dim]
    key_states : torch.Tensor
        [bsz, n_kv_heads, k_len, head_dim]
    value_states : torch.Tensor
        [bsz, n_kv_heads, k_len, head_dim]
    attention_mask : torch.Tensor, optional
        Attention mask
    dropout_p : float
        Dropout probability
    is_causal : bool
        Whether to use causal attention

    Returns
    -------
    torch.Tensor
        [bsz, n_heads, q_len, head_dim]
    """
    # Use PyTorch's scaled_dot_product_attention if available (PyTorch 2.0+)
    if hasattr(F, 'scaled_dot_product_attention'):
        # Expand KV heads if GQA
        bsz, n_heads, q_len, head_dim = query_states.shape
        n_kv_heads = key_states.shape[1]

        if n_heads != n_kv_heads:
            # Group query attention - expand KV heads
            n_groups = n_heads // n_kv_heads
            key_states = key_states.unsqueeze(2).expand(-1, -1, n_groups, -1, -1)
            key_states = key_states.reshape(bsz, n_heads, -1, head_dim)
            value_states = value_states.unsqueeze(2).expand(-1, -1, n_groups, -1, -1)
            value_states = value_states.reshape(bsz, n_heads, -1, head_dim)

        return F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )
    else:
        # Manual attention computation
        head_dim = query_states.shape[-1]
        scale = head_dim ** -0.5

        # Expand KV heads if GQA
        bsz, n_heads, q_len, _ = query_states.shape
        n_kv_heads = key_states.shape[1]

        if n_heads != n_kv_heads:
            n_groups = n_heads // n_kv_heads
            key_states = key_states.unsqueeze(2).expand(-1, -1, n_groups, -1, -1)
            key_states = key_states.reshape(bsz, n_heads, -1, head_dim)
            value_states = value_states.unsqueeze(2).expand(-1, -1, n_groups, -1, -1)
            value_states = value_states.reshape(bsz, n_heads, -1, head_dim)

        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) * scale

        if is_causal:
            k_len = key_states.shape[2]
            causal_mask = torch.triu(
                torch.ones(q_len, k_len, device=query_states.device, dtype=torch.bool),
                diagonal=k_len - q_len + 1
            )
            attn_weights = attn_weights.masked_fill(causal_mask, float('-inf'))

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)

        if dropout_p > 0.0:
            attn_weights = F.dropout(attn_weights, p=dropout_p)

        return torch.matmul(attn_weights, value_states)


def create_varlen_attention_forward(original_forward):
    """
    Create a patched attention forward that uses flash_attn_varlen_func
    when the cache is in pruned mode, with fallback to standard attention.

    Parameters
    ----------
    original_forward : callable
        The original attention forward method

    Returns
    -------
    callable
        Patched forward method
    """

    def patched_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,  # Qwen3 uses past_key_values (plural)
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # Compute Q, K, V
        if QWEN3_AVAILABLE and isinstance(self, Qwen3Attention):
            query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        else:
            query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # Apply RoPE
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # Update cache
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        dropout_rate = self.attention_dropout if self.training else 0.0

        # Check if cache is pruned and supports varlen attention
        use_varlen = (
            past_key_values is not None
            and getattr(past_key_values, "pruned", False)
            and hasattr(past_key_values, "prepare")
        )

        if use_varlen and FLASH_ATTN_AVAILABLE:
            # Use flash_attn_varlen_func for pruned cache
            query_states_prep, key_states_prep, value_states_prep, info = past_key_values.prepare(
                query_states, key_states, value_states, self.layer_idx
            )

            # Ensure consistent dtype for flash_attn (requires fp16 or bf16)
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

            # Reshape output back
            num_key_value_heads = past_key_values.n_heads_kv
            num_key_value_groups = past_key_values.n_group_kv
            attn_output = attn_output.view(
                bsz, num_key_value_heads, q_len, num_key_value_groups, self.head_dim
            ).transpose(1, 2)

        elif use_varlen:
            # Fallback: reconstruct standard format from flattened cache
            # For head-wise compressed cache without varlen support,
            # we need to pad all heads to max length and use standard attention
            # Note: This is less memory efficient but works without flash_attn

            # IMPORTANT: Update offset for tracking decode tokens even in fallback mode
            # so the per-head lengths stay consistent with the flattened cache.
            past_key_values.info["offset"][self.layer_idx] += q_len

            # Reconstruct KV from flattened format with padding
            num_kv_heads = past_key_values.n_heads_kv
            head_dim = self.head_dim
            cu_len_k = past_key_values.info["cu_len_k"][self.layer_idx]
            max_len_k = past_key_values.info["max_len_k"][self.layer_idx] + past_key_values.info["offset"][self.layer_idx]

            # Create padded tensors for KV
            padded_keys = torch.zeros(
                bsz, num_kv_heads, max_len_k, head_dim,
                dtype=key_states.dtype, device=key_states.device
            )
            padded_values = torch.zeros(
                bsz, num_kv_heads, max_len_k, head_dim,
                dtype=value_states.dtype, device=value_states.device
            )

            # Create attention mask for padding (True = masked/invalid)
            padding_mask = torch.ones(
                bsz, 1, 1, max_len_k,
                dtype=torch.bool, device=key_states.device
            )

            # Fill in the actual KV values for each head
            for h in range(num_kv_heads):
                start_idx = cu_len_k[h].item()
                end_idx = cu_len_k[h + 1].item()
                head_len = end_idx - start_idx

                if head_len > 0:
                    # Get KV for this head from flattened cache
                    head_keys = key_states[start_idx:end_idx]  # [head_len, head_dim]
                    head_values = value_states[start_idx:end_idx]

                    # Place at the END of the padded tensor (right-aligned for causal attention)
                    pad_start = max_len_k - head_len
                    padded_keys[0, h, pad_start:] = head_keys
                    padded_values[0, h, pad_start:] = head_values

                    # Unmask the valid positions
                    padding_mask[0, 0, 0, pad_start:] = False

            # Convert padding mask to attention mask (additive)
            attn_mask = torch.zeros_like(padding_mask, dtype=query_states.dtype)
            attn_mask.masked_fill_(padding_mask, float('-inf'))

            # Use standard attention with the padded KV and mask
            attn_output = _attention_fallback(
                query_states,
                padded_keys,
                padded_values,
                attention_mask=attn_mask,
                dropout_p=dropout_rate,
                is_causal=False,  # We handle masking explicitly
            )

        elif FLASH_ATTN_UTILS_AVAILABLE and FLASH_ATTN_AVAILABLE and _flash_attention_forward is not None:
            # Standard FlashAttention path (requires flash_attn)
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
                is_causal=getattr(self, 'is_causal', True),
            )

        else:
            # Pure PyTorch fallback
            attn_output = _attention_fallback(
                query_states,
                key_states,
                value_states,
                attention_mask=attention_mask,
                dropout_p=dropout_rate,
                is_causal=getattr(self, 'is_causal', True),
            )
            # Rearrange for output
            attn_output = attn_output.transpose(1, 2)

        attn_output = attn_output.contiguous().view(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)

        return attn_output, None

    return patched_forward


def patch_model_attention(model, require_flash_attn: bool = False):
    """
    Patch all attention modules in a model to support varlen FlashAttention.

    Parameters
    ----------
    model : PreTrainedModel
        The model to patch
    require_flash_attn : bool
        If True, raise error when flash_attn is not available.
        If False, use fallback implementation.

    Returns
    -------
    list
        List of original forward methods for restoration
    """
    if require_flash_attn and not FLASH_ATTN_AVAILABLE:
        raise ImportError(
            "flash_attn is required for varlen attention. "
            "Install with: pip install flash-attn --no-build-isolation"
        )

    if not FLASH_ATTN_AVAILABLE:
        print("[Warning] flash_attn not available. Using fallback attention (less efficient).")

    original_forwards = []

    for layer in model.model.layers:
        attn_module = layer.self_attn
        original_forwards.append(attn_module.forward)
        # Use types.MethodType to properly bind the patched forward as a method
        patched_fn = create_varlen_attention_forward(attn_module.forward)
        attn_module.forward = types.MethodType(patched_fn, attn_module)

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
