# SPDX-License-Identifier: Apache-2.0
#
# Batch-aware attention patch for EvictCacheBatch.
#
# Design notes:
#   - The FLASH_ATTN_AVAILABLE main path in the single-batch patch already
#     works for batch > 1 *as long as* the cache's prepare() returns a
#     batch-major packed layout with cu_len_q / cu_len_k sized for B*H_kv
#     slots. EvictCacheBatch.prepare() does exactly that.
#   - The SDPA fallback in the single-batch patch hard-codes batch index 0
#     and per-head (not per-slot) cu_len_k indexing — that path is rewritten
#     here to index per (batch, head).
#
# Kept in a separate file so the single-batch patch stays untouched.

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


def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True):
    """Standard SDPA with GQA expansion. q: [B, Hq, L, D], k/v: [B, Hkv, Lk, D]."""
    bsz, n_heads, q_len, head_dim = q.shape
    n_kv_heads = k.shape[1]
    if n_heads != n_kv_heads:
        g = n_heads // n_kv_heads
        k = k.unsqueeze(2).expand(-1, -1, g, -1, -1).reshape(bsz, n_heads, -1, head_dim)
        v = v.unsqueeze(2).expand(-1, -1, g, -1, -1).reshape(bsz, n_heads, -1, head_dim)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal
    )


def create_varlen_batch_attention_forward(original_forward):
    """Batch-aware attention forward. Main path = varlen (as-is); fallback = SDPA."""

    def patched_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        if QWEN3_AVAILABLE and isinstance(self, Qwen3Attention):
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
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        dropout_rate = self.attention_dropout if self.training else 0.0

        use_varlen = (
            past_key_values is not None
            and getattr(past_key_values, "pruned", False)
            and hasattr(past_key_values, "prepare")
        )

        if use_varlen and FLASH_ATTN_AVAILABLE:
            q_prep, k_prep, v_prep, info = past_key_values.prepare(
                query_states, key_states, value_states, self.layer_idx
            )

            target_dtype = torch.bfloat16
            q_prep = q_prep.to(target_dtype)
            k_prep = k_prep.to(target_dtype)
            v_prep = v_prep.to(target_dtype)

            attn_output = flash_attn_varlen_func(
                q_prep, k_prep, v_prep,
                cu_seqlens_q=info["cu_len_q"],
                cu_seqlens_k=info["cu_len_k"],
                max_seqlen_q=info["max_len_q"],
                max_seqlen_k=info["max_len_k"],
                dropout_p=dropout_rate,
                causal=True,
            )

            # [B*H_kv*q_len, G, D] -> [B, H_kv, q_len, G, D] -> [B, q_len, H_kv, G, D]
            H_kv = past_key_values.n_heads_kv
            G = past_key_values.n_group_kv
            attn_output = attn_output.view(bsz, H_kv, q_len, G, self.head_dim).transpose(1, 2)

        elif use_varlen:
            # Batch-aware SDPA fallback. Reconstruct [B, H_kv, max_len, D] from flat slot layout.
            past_key_values.info["offset"][self.layer_idx] += q_len

            B_cache = past_key_values.batch_size
            H_kv = past_key_values.n_heads_kv
            head_dim = self.head_dim
            assert bsz == B_cache, f"attention bsz {bsz} != cache bsz {B_cache}"

            cu_len_k = past_key_values.info["cu_len_k"][self.layer_idx]  # [B*H_kv+1]
            max_len_k = (
                past_key_values.info["max_len_k"][self.layer_idx]
                + past_key_values.info["offset"][self.layer_idx]
            )

            padded_keys = torch.zeros(
                bsz, H_kv, max_len_k, head_dim,
                dtype=key_states.dtype, device=key_states.device,
            )
            padded_values = torch.zeros(
                bsz, H_kv, max_len_k, head_dim,
                dtype=value_states.dtype, device=value_states.device,
            )
            padding_mask = torch.ones(
                bsz, 1, 1, max_len_k, dtype=torch.bool, device=key_states.device
            )
            # We'll union-valid across heads so SDPA sees a single key-side mask
            # per batch row. For causal correctness we right-align each slot and
            # apply a per-slot valid mask below via attn_mask.
            # NOTE: right-align per slot is not possible with a single padded
            # tensor if slot lengths differ per head. Instead, left-align each
            # slot and rely on explicit attn_mask per head.
            attn_mask = torch.full(
                (bsz, H_kv, q_len, max_len_k),
                float("-inf"),
                dtype=query_states.dtype,
                device=key_states.device,
            )

            cu_list = cu_len_k.tolist()
            for b in range(bsz):
                for h in range(H_kv):
                    s = b * H_kv + h
                    start = int(cu_list[s])
                    end = int(cu_list[s + 1])
                    L = end - start
                    if L == 0:
                        continue
                    padded_keys[b, h, :L] = key_states[start:end]
                    padded_values[b, h, :L] = value_states[start:end]
                    # Causal: the j-th query (0..q_len-1) attends to all retained
                    # past tokens (indices 0..L - q_len + j).
                    for j in range(q_len):
                        last = L - q_len + j
                        if last >= 0:
                            attn_mask[b, h, j, : last + 1] = 0.0

            # Expand KV heads to Q heads (GQA).
            n_groups = query_states.shape[1] // H_kv
            padded_keys = (
                padded_keys.unsqueeze(2)
                .expand(-1, -1, n_groups, -1, -1)
                .reshape(bsz, H_kv * n_groups, max_len_k, head_dim)
            )
            padded_values = (
                padded_values.unsqueeze(2)
                .expand(-1, -1, n_groups, -1, -1)
                .reshape(bsz, H_kv * n_groups, max_len_k, head_dim)
            )
            attn_mask = (
                attn_mask.unsqueeze(2)
                .expand(-1, -1, n_groups, -1, -1)
                .reshape(bsz, H_kv * n_groups, q_len, max_len_k)
            )

            attn_output = F.scaled_dot_product_attention(
                query_states,
                padded_keys,
                padded_values,
                attn_mask=attn_mask,
                dropout_p=dropout_rate,
                is_causal=False,
            )
            attn_output = attn_output.transpose(1, 2)  # -> [B, q_len, Hq, D]

        elif FLASH_ATTN_UTILS_AVAILABLE and FLASH_ATTN_AVAILABLE and _flash_attention_forward is not None:
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
            attn_output = _flash_attention_forward(
                query_states, key_states, value_states, None, q_len,
                dropout=dropout_rate,
                sliding_window=getattr(self, "sliding_window", None),
                is_causal=getattr(self, "is_causal", True),
            )

        else:
            attn_output = _sdpa(
                query_states, key_states, value_states,
                attn_mask=attention_mask,
                dropout_p=dropout_rate,
                is_causal=getattr(self, "is_causal", True),
            )
            attn_output = attn_output.transpose(1, 2)

        attn_output = attn_output.contiguous().view(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return patched_forward


def patch_model_attention_batch(model, require_flash_attn: bool = True):
    """Patch attention modules for batch-aware varlen operation.

    Defaults to require_flash_attn=True because the SDPA fallback is
    quadratic in the per-row padded length and much slower than varlen
    for realistic batch sizes.
    """
    if require_flash_attn and not FLASH_ATTN_AVAILABLE:
        raise ImportError(
            "flash_attn is required for batch varlen attention. "
            "Install with: pip install flash-attn --no-build-isolation"
        )
    if not FLASH_ATTN_AVAILABLE:
        print("[Warning] flash_attn not available. Using SDPA fallback (slower).")

    original_forwards = []
    for layer in model.model.layers:
        attn_module = layer.self_attn
        original_forwards.append(attn_module.forward)
        patched_fn = create_varlen_batch_attention_forward(attn_module.forward)
        attn_module.forward = types.MethodType(patched_fn, attn_module)
    return original_forwards


def restore_model_attention_batch(model, original_forwards):
    for layer, orig_forward in zip(model.model.layers, original_forwards):
        layer.self_attn.forward = orig_forward
