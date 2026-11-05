"""decode-dense attention patch.

Decode step (q_len==1, DDCache): append new KV to the dense buffer, attend to
flat-base (varlen) + dense (regular), merge by LSE. Prefill / probe forward
(q_len>1): fall back to the stock flat forward (already installed).

Install: patch the model with the stock flat batch attention FIRST, then wrap
each layer with the DD version. Returns the pre-patch originals for restore.
"""
from types import MethodType

import torch
from flash_attn import flash_attn_varlen_func, flash_attn_func

from queen.attention.varlen_patch_batch import (
    apply_rotary_pos_emb, FLASH_ATTN_AVAILABLE, QWEN3_AVAILABLE,
    patch_model_attention_batch, restore_model_attention_batch,
)
try:
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
except Exception:
    Qwen3Attention = ()

from queen.cache.dd_cache import DDCache


def _dd_forward_factory(stock_fwd):
    """stock_fwd: the stock flat patched_forward, BOUND to the attn module."""
    def patched_forward(self, hidden_states, position_embeddings,
                        attention_mask=None, past_key_values=None,
                        cache_position=None, **kwargs):
        bsz, q_len, _ = hidden_states.size()
        cache = past_key_values
        is_dd_decode = (
            isinstance(cache, DDCache) and getattr(cache, "pruned", False)
            and q_len == 1 and FLASH_ATTN_AVAILABLE
        )
        if not is_dd_decode:
            return stock_fwd(hidden_states, position_embeddings, attention_mask,
                             past_key_values, cache_position, **kwargs)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        if QWEN3_AVAILABLE and isinstance(self, Qwen3Attention):
            q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        else:
            q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)     # q:[B,Hq,1,D] k:[B,Hkv,1,D]

        L = self.layer_idx
        D = self.head_dim
        B, H, G = cache.batch_size, cache.n_heads_kv, cache.n_group_kv
        dt = torch.bfloat16

        cache.append_decode(k, v, L)                    # O(1) dense write

        # base attention: varlen over flat base (cu_len_k unchanged during decode)
        q_slot = q.view(B, H, G, 1, D).transpose(2, 3).reshape(-1, G, D).to(dt)
        k_base = cache.key_cache[L].view(-1, 1, D).to(dt)
        v_base = cache.value_cache[L].view(-1, 1, D).to(dt)
        cu_k = cache.info["cu_len_k"][L].to(torch.int32)
        cu_q = cache.info["cu_head"].to(torch.int32)
        max_k = int((cu_k[1:] - cu_k[:-1]).max().item())
        out_b, lse_b, _ = flash_attn_varlen_func(
            q_slot, k_base, v_base, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            max_seqlen_q=1, max_seqlen_k=max_k, causal=False, return_attn_probs=True)

        # dense attention: regular over dense buffer
        k_den, v_den = cache.dense_kv(L)                # [B, t, H, D]
        out_d, lse_d, _ = flash_attn_func(
            q.transpose(1, 2).to(dt), k_den.to(dt), v_den.to(dt),
            causal=False, return_attn_probs=True)       # out_d [B,1,Hq,D], lse_d [B,Hq,1]

        # LSE merge
        lse_b_r = lse_b.transpose(0, 1).unsqueeze(-1).float()          # [B*H, G, 1]
        lse_d_r = lse_d.view(B, H, G, 1).reshape(B * H, G, 1).float()
        m = torch.maximum(lse_b_r, lse_d_r)
        wb, wd = torch.exp(lse_b_r - m), torch.exp(lse_d_r - m)
        out_d_slot = out_d.view(B, 1, H, G, D).permute(0, 2, 1, 3, 4).reshape(B * H, G, D)
        merged = (out_b.float() * wb + out_d_slot.float() * wd) / (wb + wd)

        attn_output = merged.to(dt).view(B, H, 1, G, D).transpose(1, 2)  # [B,1,H,G,D]
        attn_output = attn_output.contiguous().view(bsz, 1, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return patched_forward


def patch_model_attention_dd(model, require_flash_attn=True):
    stock_originals = patch_model_attention_batch(model, require_flash_attn=require_flash_attn)
    for layer in model.model.layers:
        attn = layer.self_attn
        stock_fwd = attn.forward   # bound stock flat patched_forward
        attn.forward = MethodType(_dd_forward_factory(stock_fwd), attn)
    return stock_originals


def restore_model_attention_dd(model, originals):
    restore_model_attention_batch(model, originals)
