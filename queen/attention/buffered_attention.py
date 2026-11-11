from types import MethodType

import torch
from flash_attn import flash_attn_func, flash_attn_varlen_func
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from queen.attention.varlen_patch import patch_model_attention
from queen.cache.buffered_cache import BufferedEvictCache


def _buffered_forward_factory(stock_fwd):
    def patched_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()
        cache = past_key_values
        is_buffered_decode = isinstance(cache, BufferedEvictCache) and getattr(cache, "pruned", False) and q_len == 1
        if not is_buffered_decode:
            return stock_fwd(
                hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, **kwargs
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        if isinstance(self, Qwen3Attention):
            q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        else:
            q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        L = self.layer_idx
        D = self.head_dim
        B, H, G = cache.batch_size, cache.n_heads_kv, cache.n_group_kv
        dt = torch.bfloat16

        cache.append_decode(k, v, L)

        q_slot = q.view(B, H, G, 1, D).transpose(2, 3).reshape(-1, G, D).to(dt)
        k_base = cache.key_cache[L].view(-1, 1, D).to(dt)
        v_base = cache.value_cache[L].view(-1, 1, D).to(dt)
        cu_k = cache.info["cu_len_k"][L].to(torch.int32)
        cu_q = cache.info["cu_head"].to(torch.int32)
        max_k = int((cu_k[1:] - cu_k[:-1]).max().item())
        out_b, lse_b, _ = flash_attn_varlen_func(
            q_slot,
            k_base,
            v_base,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=1,
            max_seqlen_k=max_k,
            causal=False,
            return_attn_probs=True,
        )

        k_den, v_den = cache.dense_kv(L)
        out_d, lse_d, _ = flash_attn_func(
            q.transpose(1, 2).to(dt), k_den.to(dt), v_den.to(dt), causal=False, return_attn_probs=True
        )

        lse_b_r = lse_b.transpose(0, 1).unsqueeze(-1).float()
        lse_d_r = lse_d.view(B, H, G, 1).reshape(B * H, G, 1).float()
        m = torch.maximum(lse_b_r, lse_d_r)
        wb, wd = torch.exp(lse_b_r - m), torch.exp(lse_d_r - m)
        out_d_slot = out_d.view(B, 1, H, G, D).permute(0, 2, 1, 3, 4).reshape(B * H, G, D)
        merged = (out_b.float() * wb + out_d_slot.float() * wd) / (wb + wd)

        attn_output = merged.to(dt).view(B, H, 1, G, D).transpose(1, 2)
        attn_output = attn_output.contiguous().view(bsz, 1, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return patched_forward


def patch_model_attention_buffered(model):
    stock_originals = patch_model_attention(model)
    for layer in model.model.layers:
        attn = layer.self_attn
        stock_fwd = attn.forward
        attn.forward = MethodType(_buffered_forward_factory(stock_fwd), attn)
    return stock_originals
