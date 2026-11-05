# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# KVzip-style EvictCache for kvpress
# Supports head-wise compression with variable-length FlashAttention

from typing import Any, Dict, Optional, Tuple
import torch
from transformers import DynamicCache


class EvictCache(DynamicCache):
    """
    KV cache that supports head-wise eviction with variable-length FlashAttention.

    After pruning, the cache is stored in a flattened format where each head can have
    a different sequence length. This enables true memory savings from head-wise compression.

    Parameters
    ----------
    model : PreTrainedModel
        The model to create cache for
    n_sink : int
        Number of sink tokens to always retain (typically system prompt tokens)
    """

    def __init__(self, model, n_sink: int = 4):
        super().__init__()
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.n_layers = model.config.num_hidden_layers
        self.n_heads = model.config.num_attention_heads
        self.n_heads_kv = model.config.num_key_value_heads
        self.n_group_kv = self.n_heads // self.n_heads_kv
        self.head_dim = model.config.head_dim if hasattr(model.config, 'head_dim') else model.config.hidden_size // self.n_heads

        self.n_sink = n_sink
        self.ctx_len = 0  # Will be set during pruning

        self.pruned = False  # whether KV cache is pruned or not

        # Valid mask for sink tokens (always kept)
        self.valid_pad = None  # Will be initialized when we know sink length

        # Per-layer valid mask: [n_layers, 1, kv_heads, ctx_len]
        self.valid = None

        # Flatten mode info
        self.info = {"flatten": False, "offset": None}

        # Double-buffer pool for _update_flatten_view to avoid CUDA allocator fragmentation.
        # Key: (layer_idx, is_key_bool), Value: [buf_A, buf_B, write_to_idx]
        self._flatten_bufs: Dict[tuple, list] = {}

    def _init_valid_pad(self):
        """Initialize valid_pad for sink tokens."""
        if self.valid_pad is None and self.n_sink > 0:
            self.valid_pad = torch.ones(
                (1, self.n_heads_kv, self.n_sink),
                dtype=torch.bool,
                device=self.device
            )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update KV cache. Handles both standard and flatten modes.
        """
        if cache_kwargs is None:
            cache_kwargs = {}

        if layer_idx == 0:
            seen_token = cache_kwargs.get("seen_token", key_states.size(-2))
            self._seen_tokens += seen_token

        # Update the cache
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)

        elif self.info["flatten"]:
            # Flatten mode: append to flattened cache per head
            cu_klen = self.info["cu_len_k"][layer_idx]
            head_lens = self.info["len_k"][layer_idx] + self.info["offset"][layer_idx]

            dim = key_states.size(-1)
            self.key_cache[layer_idx] = self._update_flatten_buffered(
                self.key_cache[layer_idx],
                key_states.contiguous().view(-1, dim),
                head_lens,
                layer_idx, True,
            )
            self.value_cache[layer_idx] = self._update_flatten_buffered(
                self.value_cache[layer_idx],
                value_states.contiguous().view(-1, dim),
                head_lens,
                layer_idx, False,
            )

        else:
            # Standard mode: concatenate
            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], key_states], dim=-2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=-2
            )

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def _update_flatten_buffered(
        self,
        cache: torch.Tensor,
        new_kv: torch.Tensor,
        head_lens: torch.Tensor,
        layer_idx: int,
        is_key: bool,
    ) -> torch.Tensor:
        """
        Update flattened cache using double-buffered writes to avoid CUDA
        allocator fragmentation.

        Without buffering, every decode step allocates a new tensor and frees
        the old one.  The freed blocks can't be reused (slightly different
        sizes), causing ~28 GB of wasted reserved memory over 256 steps.

        With double buffering we keep exactly two pre-allocated tensors per
        (layer, key/value) and alternate writes between them.  No new
        allocations after the first two steps.
        """
        # Ensure new_kv matches cache dtype (e.g., INT4 model may produce float32)
        if new_kv.dtype != cache.dtype:
            new_kv = new_kv.to(cache.dtype)

        n_heads_kv = len(head_lens)
        dim = new_kv.size(-1)
        q_len = new_kv.size(0) // n_heads_kv
        new_total_len = cache.size(0) + n_heads_kv * q_len

        buf_key = (layer_idx, is_key)

        if buf_key not in self._flatten_bufs:
            # First call: allocate two buffers with slack for future growth
            slack = n_heads_kv * 512
            buf_size = new_total_len + slack
            buf_A = torch.empty(buf_size, dim, dtype=cache.dtype, device=cache.device)
            buf_B = torch.empty(buf_size, dim, dtype=cache.dtype, device=cache.device)
            self._flatten_bufs[buf_key] = [buf_A, buf_B, 0]

        bufs = self._flatten_bufs[buf_key]
        write_idx = bufs[2]
        write_buf = bufs[write_idx]

        # Grow buffer if slack exhausted
        if write_buf.size(0) < new_total_len:
            slack = n_heads_kv * 512
            write_buf = torch.empty(new_total_len + slack, dim, dtype=cache.dtype, device=cache.device)
            bufs[write_idx] = write_buf

        # Copy old segments and insert new tokens into the write buffer.
        # cache lives in the OTHER buffer, so there is no aliasing.
        dst = write_buf
        old_offset = 0
        new_offset = 0
        for h in range(n_heads_kv):
            old_len = int(head_lens[h].item())
            dst[new_offset:new_offset + old_len] = cache[old_offset:old_offset + old_len]
            kv_start = h * q_len
            dst[new_offset + old_len:new_offset + old_len + q_len] = new_kv[kv_start:kv_start + q_len]
            old_offset += old_len
            new_offset += old_len + q_len

        # Toggle: next call writes to the other buffer
        bufs[2] = 1 - write_idx

        return dst[:new_total_len]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        if len(self.key_cache) <= layer_idx:
            return 0
        return self._seen_tokens

    def _mem(self) -> float:
        """Returns the memory usage of the cache in GB."""
        mem = 0
        for i in range(len(self.key_cache)):
            mem += self.key_cache[i].numel() * self.key_cache[i].element_size()
        mem *= 2  # key + value
        return round(mem / 10**9, 3)

    def set_valid_mask(self, valid_mask: torch.Tensor, ctx_len: int):
        """
        Set the valid mask for pruning.

        Parameters
        ----------
        valid_mask : torch.Tensor
            Shape [n_layers, 1, kv_heads, ctx_len], True = keep, False = evict
        ctx_len : int
            The context length (excluding sink tokens)
        """
        self.valid = valid_mask
        self.ctx_len = ctx_len
        self._init_valid_pad()

    def prune(self):
        """
        Prune the KV cache using the valid mask and convert to flatten format.

        This performs actual eviction - memory will be freed.
        """
        if self.valid is None:
            raise ValueError("Valid mask not set. Call set_valid_mask() first.")

        self.prepare_init()
        self.pruned = True

        # Keep _seen_tokens at original sequence length to avoid RoPE position collision.
        # After pruning, cached keys retain their original RoPE embeddings.
        # New decode tokens must get positions BEYOND all existing cached positions.
        max_kept = max(self.info["max_len_k"])
        self._seen_tokens = self.info["original_seq_len"]

        # Calculate compression stats
        kept = self.valid.float().mean().item()
        print(f"[EvictCache] Pruned to {kept:.2%} retention, {self._mem():.3f} GB, max_seq_len={max_kept}")

    def _get_valid(self, layer_idx: int, n_seq: int) -> torch.Tensor:
        """
        Get full valid mask for the given layer including sink tokens and any new tokens.

        Parameters
        ----------
        layer_idx : int
            Layer index
        n_seq : int
            Total sequence length in the cache

        Returns
        -------
        torch.Tensor
            Valid mask [1, kv_heads, n_seq]
        """
        # Start with sink tokens (always valid)
        if self.valid_pad is not None:
            valid = torch.cat([self.valid_pad, self.valid[layer_idx]], dim=-1)
        else:
            valid = self.valid[layer_idx]

        # Pad with ones for any tokens beyond the scored region (e.g., new decode tokens)
        if valid.shape[-1] < n_seq:
            size = list(valid.shape)
            size[-1] = n_seq - valid.shape[-1]
            ones = torch.ones(size, device=valid.device, dtype=torch.bool)
            valid = torch.cat([valid, ones], dim=-1)

        return valid

    def prepare_init(self):
        """
        Evict KV pairs and prepare metadata for FlashAttention varlen.

        This converts the cache from standard [bsz, heads, seq, dim] format
        to flattened format where each head's KV is stored contiguously.
        Also stores position mapping for potential re-scoring.
        """
        len_k_layers = []
        max_len_k_layers = []
        cu_len_k_layers = []
        position_map_layers = []  # Store original positions for each head

        for layer_idx in range(len(self.key_cache)):
            _, _, klen, dim = self.key_cache[layer_idx].shape
            valid = self._get_valid(layer_idx, klen)

            # Store position mapping: which original positions are kept for each head
            # valid shape: [1, kv_heads, seq_len]
            position_map = []
            for h in range(self.n_heads_kv):
                # Get indices where valid[0, h, :] is True
                kept_positions = torch.where(valid[0, h])[0]
                position_map.append(kept_positions)
            position_map_layers.append(position_map)

            # Flatten and filter by valid mask
            # key_cache shape: [1, kv_heads, seq_len, dim] -> flatten to [kv_heads * seq_len, dim]
            # then select only valid positions
            self.key_cache[layer_idx] = (
                self.key_cache[layer_idx]
                .contiguous()
                .view(-1, dim)[valid.view(-1)]
            )
            self.value_cache[layer_idx] = (
                self.value_cache[layer_idx]
                .contiguous()
                .view(-1, dim)[valid.view(-1)]
            )

            # Compute per-head lengths
            lens_k_head = valid.sum(-1).squeeze().int()  # [kv_heads]
            cu_seqlens_k = lens_k_head.cumsum(0).int()
            cu_seqlens_k = torch.cat([
                torch.tensor([0], dtype=torch.int32, device=self.device),
                cu_seqlens_k
            ])

            len_k_layers.append(lens_k_head)
            max_len_k_layers.append(lens_k_head.max().item())
            cu_len_k_layers.append(cu_seqlens_k)

        cu_head = torch.arange(self.n_heads_kv + 1, dtype=torch.int32, device=self.device)
        self.info = {
            "flatten": True,
            "cu_head": cu_head,
            "len_k": len_k_layers,           # per-head KV lengths per layer
            "max_len_k": max_len_k_layers,   # max KV length per layer
            "cu_len_k": cu_len_k_layers,     # cumulative KV lengths per layer
            "offset": [0 for _ in range(len(self.key_cache))],  # decode offset per layer
            "position_map": position_map_layers,  # original positions for re-scoring
            "original_seq_len": klen,        # original sequence length before flatten
        }
        self._flatten_bufs.clear()  # cache tensors changed, invalidate buffers

    def prepare(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """
        Prepare Q/K/V for flash_attn_varlen_func.

        Parameters
        ----------
        query_states : torch.Tensor
            [bsz, n_heads, q_len, dim]
        key_states : torch.Tensor
            Flattened keys [total_k_len, dim]
        value_states : torch.Tensor
            Flattened values [total_v_len, dim]
        layer_idx : int
            Layer index

        Returns
        -------
        tuple
            (query_states, key_states, value_states, info) ready for flash_attn_varlen_func
        """
        bsz, n_heads_q, q_len, dim = query_states.shape

        # Prepare queries: reshape for varlen attention
        # [bsz, n_heads, q_len, dim] -> [bsz * n_heads_kv * q_len, n_group_kv, dim]
        query_states = query_states.view(bsz, self.n_heads_kv, self.n_group_kv, q_len, dim)
        query_states = query_states.transpose(2, 3).contiguous().view(
            -1, self.n_group_kv, dim
        )  # [bsz * n_heads_kv * q_len, n_group_kv, dim]

        cu_len_q = q_len * self.info["cu_head"]

        # Update offset for this layer
        self.info["offset"][layer_idx] += q_len
        self.info["cu_len_k"][layer_idx] = (self.info["cu_len_k"][layer_idx] + cu_len_q).to(torch.int32)

        info = {
            "cu_len_q": cu_len_q.to(torch.int32),
            "cu_len_k": self.info["cu_len_k"][layer_idx],
            "max_len_q": q_len,
            "max_len_k": self.info["max_len_k"][layer_idx] + self.info["offset"][layer_idx]
        }

        return (
            query_states,
            key_states.view(-1, 1, dim),
            value_states.view(-1, 1, dim),
            info
        )


    @classmethod
    def from_dynamic_cache(cls, cache: DynamicCache, model, n_sink: int = 4) -> "EvictCache":
        """
        Create EvictCache from an existing DynamicCache.

        Parameters
        ----------
        cache : DynamicCache
            Existing cache to convert
        model : PreTrainedModel
            The model
        n_sink : int
            Number of sink tokens

        Returns
        -------
        EvictCache
            New EvictCache with copied data
        """
        evict_cache = cls(model, n_sink=n_sink)

        # Move keys and values from DynamicCache (transfer ownership, no clone)
        # This avoids 2x memory peak from having both DynamicCache and EvictCache
        evict_cache.key_cache = []
        evict_cache.value_cache = []
        seen_tokens = cache.get_seq_length()
        for layer in cache.layers:
            evict_cache.key_cache.append(layer.keys)
            evict_cache.value_cache.append(layer.values)
            # Release references from DynamicCache to avoid double memory
            layer.keys = None
            layer.values = None

        evict_cache._seen_tokens = seen_tokens
        return evict_cache

    # -------------------- Sparse scoring support --------------------

    def snapshot(self) -> dict:
        """
        Save minimal metadata needed to restore cache state after probe forward.
        Does NOT clone KV tensors — only records current boundaries.
        """
        n_layers = len(self.key_cache)
        return {
            "cu_len_k": [self.info["cu_len_k"][l].clone() for l in range(n_layers)],
            "len_k": [self.info["len_k"][l].clone() for l in range(n_layers)],
            "max_len_k": list(self.info["max_len_k"]),
            "offset": list(self.info["offset"]),
            "kv_len": [self.key_cache[l].shape[0] for l in range(n_layers)],
            "seen_tokens": self._seen_tokens,
        }

    def restore_snapshot(self, snap: dict):
        """
        Restore cache state from snapshot, trimming probe-appended tokens.

        _update_flatten_view inserts new tokens at the END of each head's
        segment, shifting subsequent heads' start positions.  A naive
        ``cache[:orig_len]`` trim therefore mixes data across heads.

        Instead, we use the *current* cu_len_k (which reflects the
        post-insert layout) to extract each head's original tokens, then
        concatenate them back into the correct contiguous layout.
        """
        for layer_idx in range(len(self.key_cache)):
            # Current cu_len_k reflects the layout AFTER _update_flatten_view
            # ran during the probe forward (tokens interleaved per head).
            current_cu = self.info["cu_len_k"][layer_idx]
            snap_len = snap["len_k"][layer_idx]
            snap_offset = snap["offset"][layer_idx]

            # Per-head original token count (before probe tokens were added)
            head_lens = (snap_len + snap_offset).tolist()

            # Extract only the original (pre-probe) tokens for each head
            key_parts = []
            val_parts = []
            for h in range(self.n_heads_kv):
                start = int(current_cu[h].item())
                hlen = int(head_lens[h])
                key_parts.append(self.key_cache[layer_idx][start:start + hlen])
                val_parts.append(self.value_cache[layer_idx][start:start + hlen])

            self.key_cache[layer_idx] = torch.cat(key_parts).contiguous()
            self.value_cache[layer_idx] = torch.cat(val_parts).contiguous()

            # Restore metadata
            self.info["cu_len_k"][layer_idx] = snap["cu_len_k"][layer_idx]
            self.info["len_k"][layer_idx] = snap["len_k"][layer_idx]
            self.info["max_len_k"][layer_idx] = snap["max_len_k"][layer_idx]
            self.info["offset"][layer_idx] = snap["offset"][layer_idx]
        self._seen_tokens = snap["seen_tokens"]
        self._flatten_bufs.clear()  # cache tensors changed, invalidate buffers

    def reprune(self, valid_mask: torch.Tensor, score_len: list):
        """
        Re-prune an already-flattened EvictCache using a new valid_mask.

        Optimized: flat boolean mask per layer for single-shot key/value indexing,
        batch .tolist() to minimize GPU syncs.

        Parameters
        ----------
        valid_mask : torch.Tensor
            [n_layers, 1, kv_heads, max_scored], True = keep
        score_len : list of tensors
            Per-layer, per-head: total tokens per head that were scored (len_k + offset)
        """
        original_seq_len = self.info.get("original_seq_len", 0)

        new_len_k = []
        new_max_len_k = []
        new_cu_len_k = []
        new_position_map = []

        for layer_idx in range(len(self.key_cache)):
            old_cu = self.info["cu_len_k"][layer_idx]
            old_cu_list = old_cu.tolist()  # Single GPU sync per layer
            old_len_k_list = self.info["len_k"][layer_idx].tolist()
            score_len_list = score_len[layer_idx].tolist()

            total_flat = int(old_cu_list[-1])

            # Build flat boolean mask for entire flattened cache
            flat_keep = torch.ones(total_flat, dtype=torch.bool, device=self.device)

            total_lens = []

            # Batch: compute per-head kept counts with minimal GPU sync
            head_valids = []
            for h in range(self.n_heads_kv):
                old_start = int(old_cu_list[h])
                scored_len_h = int(score_len_list[h])
                head_valid = valid_mask[layer_idx, 0, h, :scored_len_h]
                flat_keep[old_start:old_start + scored_len_h] = head_valid
                head_valids.append(head_valid)

            # Single boolean indexing for entire layer
            self.key_cache[layer_idx] = self.key_cache[layer_idx][flat_keep]
            self.value_cache[layer_idx] = self.value_cache[layer_idx][flat_keep]

            # Compute per-head kept counts
            for h in range(self.n_heads_kv):
                old_start = int(old_cu_list[h])
                old_end = int(old_cu_list[h + 1])
                scored_len_h = int(score_len_list[h])
                kept = int(head_valids[h].sum().item())
                unscored_tail = old_end - old_start - scored_len_h
                kept += unscored_tail
                total_lens.append(kept)

            # Position map rebuild (CPU-heavy, skip when KEEP counts are cached)
            old_pmap = self.info["position_map"][layer_idx]
            pmap_parts = []
            for h in range(self.n_heads_kv):
                old_scored_len = int(old_len_k_list[h])
                scored_len_h = int(score_len_list[h])
                head_valid = head_valids[h]

                if old_scored_len > 0:
                    old_positions = old_pmap[h][:old_scored_len]
                    scored_valid = head_valid[:old_scored_len]
                    if isinstance(old_positions, torch.Tensor):
                        survived_pos = old_positions[scored_valid.cpu()]
                    else:
                        import numpy as np
                        survived_pos = torch.from_numpy(
                            np.array(old_positions)[scored_valid.cpu().numpy()]
                        )
                else:
                    survived_pos = torch.tensor([], dtype=torch.long)

                decode_count_total = scored_len_h - old_scored_len
                if decode_count_total > 0:
                    decode_valid = head_valid[old_scored_len:scored_len_h]
                    decode_survived = int(decode_valid.sum().item())
                    if decode_survived > 0:
                        all_decode_positions = torch.arange(
                            original_seq_len,
                            original_seq_len + decode_count_total,
                            dtype=torch.long,
                        )
                        decode_pos = all_decode_positions[decode_valid.cpu()]
                    else:
                        decode_pos = torch.tensor([], dtype=torch.long)
                else:
                    decode_pos = torch.tensor([], dtype=torch.long)

                head_pmap = torch.cat([survived_pos.cpu(), decode_pos.cpu()])
                pmap_parts.append(head_pmap)
            new_position_map.append(pmap_parts)

            lens_t = torch.tensor(total_lens, dtype=torch.int32, device=self.device)
            cu = torch.cat([
                torch.tensor([0], dtype=torch.int32, device=self.device),
                lens_t.cumsum(0)
            ])

            new_len_k.append(lens_t)
            new_max_len_k.append(int(lens_t.max().item()))
            new_cu_len_k.append(cu)

        self.info["len_k"] = new_len_k
        self.info["max_len_k"] = new_max_len_k
        self.info["cu_len_k"] = new_cu_len_k
        self.info["position_map"] = new_position_map
        self.info["offset"] = [0] * len(self.key_cache)
        # Do NOT reset _seen_tokens here. It already tracks the correct position
        # counter (original_seq_len + decode tokens added so far). Resetting to
        # max(max_len_k) would cause RoPE position collisions with surviving tokens.
        self._flatten_bufs.clear()  # cache tensors changed, invalidate buffers

    # -------------------- End sparse scoring support --------------------
