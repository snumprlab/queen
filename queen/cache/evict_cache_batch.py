# SPDX-License-Identifier: Apache-2.0
#
# Batch-aware EvictCache. Inherits EvictCache; extends cu_len_k / len_k /
# position_map / valid_pad to per-(batch, head).
#
# Assumptions (confirmed by user):
#   - Lockstep decode: all sequences advance one token per step, so
#     `_seen_tokens` and `offset[layer_idx]` stay scalars.
#   - Uniform prefill length within a batch (padded externally if needed),
#     so `original_seq_len` stays scalar.
#   - Pruning is triggered batch-wide (all sequences prune together).
#
# Layout convention (batch-major):
#   Slot index s = b * H_kv + h
#   cu_len_k[layer] shape: [B * H_kv + 1]
#   len_k[layer]    shape: [B * H_kv]
#   key_cache[layer] shape: [total_flat, dim]
#     where total_flat = sum over (b, h) of retained length per slot.
#   Flat order matches `tensor.view(-1, dim)` on [B, H_kv, L, D] — i.e.
#   batch-major, then head, then time.

from typing import Any, Dict, Optional, Tuple
import torch
from transformers import DynamicCache

from queen.cache.evict_cache import EvictCache


class EvictCacheBatch(EvictCache):
    """
    Batch-aware variant of EvictCache. Each (batch, kv_head) slot has its
    own retained length; all slots share the current decode offset.
    """

    def __init__(self, model, batch_size: int = 1, n_sink: int = 4):
        super().__init__(model, n_sink=n_sink)
        self.batch_size = batch_size

    # ---- sink padding ----

    def _init_valid_pad(self):
        if self.valid_pad is None and self.n_sink > 0:
            self.valid_pad = torch.ones(
                (self.batch_size, self.n_heads_kv, self.n_sink),
                dtype=torch.bool,
                device=self.device,
            )

    # ---- update (flatten mode insert) ----

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if cache_kwargs is None:
            cache_kwargs = {}

        if layer_idx == 0:
            seen_token = cache_kwargs.get("seen_token", key_states.size(-2))
            self._seen_tokens += seen_token

        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)

        elif self.info["flatten"]:
            # Slot-length tensor: per-slot current retained length.
            slot_lens = self.info["len_k"][layer_idx] + self.info["offset"][layer_idx]

            dim = key_states.size(-1)
            # [B, H_kv, q_len, dim] -> [B * H_kv * q_len, dim] (batch-major).
            self.key_cache[layer_idx] = self._update_flatten_buffered(
                self.key_cache[layer_idx],
                key_states.contiguous().view(-1, dim),
                slot_lens, layer_idx, True,
            )
            self.value_cache[layer_idx] = self._update_flatten_buffered(
                self.value_cache[layer_idx],
                value_states.contiguous().view(-1, dim),
                slot_lens, layer_idx, False,
            )
        else:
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
        slot_lens: torch.Tensor,
        layer_idx: int,
        is_key: bool,
    ) -> torch.Tensor:
        """Double-buffered insert. Iterates over B*H_kv slots in batch-major order.

        new_kv is [B * H_kv * q_len, dim] with slot s = b*H_kv + h occupying
        indices [s * q_len : (s + 1) * q_len].
        """
        if new_kv.dtype != cache.dtype:
            new_kv = new_kv.to(cache.dtype)

        n_slots = len(slot_lens)
        dim = new_kv.size(-1)
        q_len = new_kv.size(0) // n_slots
        new_total_len = cache.size(0) + n_slots * q_len

        buf_key = (layer_idx, is_key)
        if buf_key not in self._flatten_bufs:
            slack = n_slots * 512
            buf_size = new_total_len + slack
            buf_A = torch.empty(buf_size, dim, dtype=cache.dtype, device=cache.device)
            buf_B = torch.empty(buf_size, dim, dtype=cache.dtype, device=cache.device)
            self._flatten_bufs[buf_key] = [buf_A, buf_B, 0]

        bufs = self._flatten_bufs[buf_key]
        write_idx = bufs[2]
        write_buf = bufs[write_idx]

        if write_buf.size(0) < new_total_len:
            slack = n_slots * 512
            write_buf = torch.empty(
                new_total_len + slack, dim, dtype=cache.dtype, device=cache.device
            )
            bufs[write_idx] = write_buf

        # Vectorized interleaved copy. Profiling showed the prior per-slot
        # Python loop (with slot_lens.tolist() CPU sync and 2*n_slots small
        # GPU copies) dominated decode latency (~16 ms / layer at B=64,
        # ~34x the attention cost). The version below replaces that with
        # two index_copy_ calls and vector arithmetic on slot IDs, all on
        # device. For B=64 × H_kv=8 it collapses 1024 small ops into 2
        # kernel launches.
        dst = write_buf[:new_total_len]

        device = cache.device
        slot_lens_i64 = slot_lens.to(torch.int64)
        total_old = cache.size(0)

        # For each old token at flat position p in slot s, its destination is
        # p + s * q_len (each prior slot adds q_len new tokens before it).
        slot_ids = torch.repeat_interleave(
            torch.arange(n_slots, device=device, dtype=torch.int64),
            slot_lens_i64,
        )  # [total_old]
        old_positions = torch.arange(total_old, device=device, dtype=torch.int64)
        dst_old = old_positions + slot_ids * q_len
        dst.index_copy_(0, dst_old, cache)

        # New tokens for slot s go at positions cu_old[s+1] + s*q_len + [0..q_len).
        cu_old = torch.cat([
            torch.zeros(1, dtype=torch.int64, device=device),
            slot_lens_i64.cumsum(0),
        ])
        slot_offsets = torch.arange(n_slots, device=device, dtype=torch.int64) * q_len
        new_starts = cu_old[1:] + slot_offsets  # [n_slots]
        new_positions = (
            new_starts[:, None] + torch.arange(q_len, device=device, dtype=torch.int64)[None, :]
        ).reshape(-1)
        dst.index_copy_(0, new_positions, new_kv)

        bufs[2] = 1 - write_idx
        return dst

    # ---- valid mask helpers ----

    def set_valid_mask(self, valid_mask: torch.Tensor, ctx_len: int):
        """valid_mask shape: [n_layers, B, H_kv, ctx_len]. True = keep."""
        assert valid_mask.dim() == 4, f"expected [L, B, H, ctx], got {valid_mask.shape}"
        assert valid_mask.shape[1] == self.batch_size, (
            f"batch dim mismatch: valid_mask {valid_mask.shape[1]} vs cache {self.batch_size}"
        )
        self.valid = valid_mask
        self.ctx_len = ctx_len
        self._init_valid_pad()

    def _get_valid(self, layer_idx: int, n_seq: int) -> torch.Tensor:
        """Return [B, H_kv, n_seq] valid mask for this layer."""
        if self.valid_pad is not None:
            valid = torch.cat([self.valid_pad, self.valid[layer_idx]], dim=-1)
        else:
            valid = self.valid[layer_idx]

        if valid.shape[-1] < n_seq:
            size = list(valid.shape)
            size[-1] = n_seq - valid.shape[-1]
            ones = torch.ones(size, device=valid.device, dtype=torch.bool)
            valid = torch.cat([valid, ones], dim=-1)
        return valid

    # ---- prune / prepare_init ----

    def prune(self):
        if self.valid is None:
            raise ValueError("Valid mask not set. Call set_valid_mask() first.")

        self.prepare_init()
        self.pruned = True

        max_kept = max(self.info["max_len_k"])
        self._seen_tokens = self.info["original_seq_len"]

        kept = self.valid.float().mean().item()
        print(
            f"[EvictCacheBatch] B={self.batch_size} pruned to {kept:.2%} retention, "
            f"{self._mem():.3f} GB, max_slot_len={max_kept}"
        )

    def prepare_init(self):
        """Flatten per-layer KV into batch-major packed storage.

        For each layer:
          - Gather valid mask of shape [B, H_kv, klen].
          - Flatten K/V from [B, H_kv, klen, D] to [B*H_kv*klen, D], filter.
          - Build per-slot len_k / cu_len_k (B*H_kv+1 entries).
          - position_map: nested list [B][H_kv] of kept-position tensors.
        """
        B, H = self.batch_size, self.n_heads_kv
        len_k_layers = []
        max_len_k_layers = []
        cu_len_k_layers = []
        position_map_layers = []

        klen = None
        for layer_idx in range(len(self.key_cache)):
            bsz_c, h_c, klen, dim = self.key_cache[layer_idx].shape
            assert bsz_c == B, f"layer {layer_idx} batch {bsz_c} != {B}"
            assert h_c == H, f"layer {layer_idx} kv_heads {h_c} != {H}"

            valid = self._get_valid(layer_idx, klen)  # [B, H, klen]

            # position_map: [B][H] -> tensor of kept original positions.
            pmap_layer = []
            for b in range(B):
                pmap_b = []
                for h in range(H):
                    pmap_b.append(torch.where(valid[b, h])[0])
                pmap_layer.append(pmap_b)
            position_map_layers.append(pmap_layer)

            # Flatten K/V in batch-major order and filter by valid mask.
            self.key_cache[layer_idx] = (
                self.key_cache[layer_idx].contiguous().view(-1, dim)[valid.view(-1)]
            )
            self.value_cache[layer_idx] = (
                self.value_cache[layer_idx].contiguous().view(-1, dim)[valid.view(-1)]
            )

            # Per-slot retained length: flatten [B, H] -> [B*H].
            lens_slot = valid.sum(-1).reshape(-1).to(torch.int32)  # [B*H]
            cu = torch.cat([
                torch.tensor([0], dtype=torch.int32, device=self.device),
                lens_slot.cumsum(0).to(torch.int32),
            ])

            len_k_layers.append(lens_slot)
            max_len_k_layers.append(int(lens_slot.max().item()))
            cu_len_k_layers.append(cu)

        # cu_head: one entry per slot. Used by prepare() to build cu_len_q.
        cu_head = torch.arange(B * H + 1, dtype=torch.int32, device=self.device)
        self.info = {
            "flatten": True,
            "cu_head": cu_head,
            "len_k": len_k_layers,
            "max_len_k": max_len_k_layers,
            "cu_len_k": cu_len_k_layers,
            "offset": [0 for _ in range(len(self.key_cache))],
            "position_map": position_map_layers,
            "original_seq_len": klen,
            "batch_size": B,
        }
        self._flatten_bufs.clear()

    # ---- prepare (Q/K/V for flash_attn_varlen) ----

    def prepare(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """Pack Q/K/V for flash_attn_varlen_func with B*H_kv "sequences".

        query_states: [B, H_q, q_len, D]  (GQA: H_q = H_kv * G)
        Returns:
          q: [B*H_kv*q_len, G, D]       (each slot has G query heads)
          k: [total_k, 1, D]
          v: [total_v, 1, D]
          info: dict with cu_len_q / cu_len_k / max lens.
        """
        bsz, n_heads_q, q_len, dim = query_states.shape
        B, H, G = self.batch_size, self.n_heads_kv, self.n_group_kv
        assert bsz == B, f"Q batch {bsz} != cache batch {B}"
        assert n_heads_q == H * G, f"Q heads {n_heads_q} != H_kv*G {H*G}"

        # [B, H_kv*G, q_len, D] -> [B, H_kv, G, q_len, D]
        # -> [B, H_kv, q_len, G, D] -> [B*H_kv*q_len, G, D]
        query_states = query_states.view(B, H, G, q_len, dim)
        query_states = query_states.transpose(2, 3).contiguous().view(-1, G, dim)

        # cu_head = [0..B*H], cu_len_q = q_len * cu_head => [0, q_len, 2q, ..., B*H*q].
        cu_len_q = q_len * self.info["cu_head"]

        self.info["offset"][layer_idx] += q_len
        self.info["cu_len_k"][layer_idx] = (
            self.info["cu_len_k"][layer_idx] + cu_len_q
        ).to(torch.int32)

        info = {
            "cu_len_q": cu_len_q.to(torch.int32),
            "cu_len_k": self.info["cu_len_k"][layer_idx],
            "max_len_q": q_len,
            "max_len_k": self.info["max_len_k"][layer_idx] + self.info["offset"][layer_idx],
        }
        return (
            query_states,
            key_states.view(-1, 1, dim),
            value_states.view(-1, 1, dim),
            info,
        )

    # ---- slice (drop decode tokens, keep pruned prefill) ----


    # ---- snapshot / restore (sparse scoring support) ----

    def snapshot(self) -> dict:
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
        """Trim probe-appended tokens per slot.

        See parent docstring: _update_flatten_buffered interleaves new tokens
        at the end of each slot, so simple truncation mixes slot data.
        """
        B, H = self.batch_size, self.n_heads_kv
        for layer_idx in range(len(self.key_cache)):
            current_cu = self.info["cu_len_k"][layer_idx]
            snap_len = snap["len_k"][layer_idx]
            snap_offset = snap["offset"][layer_idx]

            slot_lens = (snap_len + snap_offset).tolist()

            key_parts, val_parts = [], []
            for s in range(B * H):
                start = int(current_cu[s].item())
                L = int(slot_lens[s])
                key_parts.append(self.key_cache[layer_idx][start:start + L])
                val_parts.append(self.value_cache[layer_idx][start:start + L])

            self.key_cache[layer_idx] = torch.cat(key_parts).contiguous()
            self.value_cache[layer_idx] = torch.cat(val_parts).contiguous()

            self.info["cu_len_k"][layer_idx] = snap["cu_len_k"][layer_idx]
            self.info["len_k"][layer_idx] = snap["len_k"][layer_idx]
            self.info["max_len_k"][layer_idx] = snap["max_len_k"][layer_idx]
            self.info["offset"][layer_idx] = snap["offset"][layer_idx]
        self._seen_tokens = snap["seen_tokens"]
        self._flatten_bufs.clear()

    # ---- reprune (apply new valid_mask on already-flattened cache) ----

    def reprune(self, valid_mask: torch.Tensor, score_len: list):
        """Reprune batch-aware cache.

        valid_mask: [n_layers, B, H_kv, max_scored]  (True = keep)
        score_len:  per-layer tensor of shape [B*H_kv] giving scored range per slot.
        """
        B, H = self.batch_size, self.n_heads_kv
        original_seq_len = self.info.get("original_seq_len", 0)

        new_len_k, new_max_len_k, new_cu_len_k = [], [], []
        new_position_map = []

        for layer_idx in range(len(self.key_cache)):
            old_cu = self.info["cu_len_k"][layer_idx]
            old_cu_list = old_cu.tolist()
            old_len_k_list = self.info["len_k"][layer_idx].tolist()
            score_len_list = score_len[layer_idx].tolist()

            total_flat = int(old_cu_list[-1])
            flat_keep = torch.ones(total_flat, dtype=torch.bool, device=self.device)

            slot_valids = []
            for b in range(B):
                for h in range(H):
                    s = b * H + h
                    old_start = int(old_cu_list[s])
                    scored_len_s = int(score_len_list[s])
                    head_valid = valid_mask[layer_idx, b, h, :scored_len_s]
                    flat_keep[old_start:old_start + scored_len_s] = head_valid
                    slot_valids.append(head_valid)

            self.key_cache[layer_idx] = self.key_cache[layer_idx][flat_keep]
            self.value_cache[layer_idx] = self.value_cache[layer_idx][flat_keep]

            total_lens = []
            for s in range(B * H):
                old_start = int(old_cu_list[s])
                old_end = int(old_cu_list[s + 1])
                scored_len_s = int(score_len_list[s])
                kept = int(slot_valids[s].sum().item())
                unscored_tail = old_end - old_start - scored_len_s
                kept += unscored_tail
                total_lens.append(kept)

            old_pmap = self.info["position_map"][layer_idx]  # [B][H] list
            pmap_layer = []
            for b in range(B):
                pmap_b = []
                for h in range(H):
                    s = b * H + h
                    old_scored_len = int(old_len_k_list[s])
                    scored_len_s = int(score_len_list[s])
                    head_valid = slot_valids[s]

                    if old_scored_len > 0:
                        old_positions = old_pmap[b][h][:old_scored_len]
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

                    decode_count_total = scored_len_s - old_scored_len
                    if decode_count_total > 0:
                        decode_valid = head_valid[old_scored_len:scored_len_s]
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

                    pmap_b.append(torch.cat([survived_pos.cpu(), decode_pos.cpu()]))
                pmap_layer.append(pmap_b)
            new_position_map.append(pmap_layer)

            lens_t = torch.tensor(total_lens, dtype=torch.int32, device=self.device)
            cu = torch.cat([
                torch.tensor([0], dtype=torch.int32, device=self.device),
                lens_t.cumsum(0),
            ])
            new_len_k.append(lens_t)
            new_max_len_k.append(int(lens_t.max().item()))
            new_cu_len_k.append(cu)

        self.info["len_k"] = new_len_k
        self.info["max_len_k"] = new_max_len_k
        self.info["cu_len_k"] = new_cu_len_k
        self.info["position_map"] = new_position_map
        self.info["offset"] = [0] * len(self.key_cache)
        self._flatten_bufs.clear()

    # ---- conversion helpers ----

    @classmethod
    def from_dynamic_cache(cls, cache: DynamicCache, model, n_sink: int = 4) -> "EvictCacheBatch":
        # Infer batch size from first layer's cache.
        seen_tokens = cache.get_seq_length()
        first_layer = cache.layers[0]
        bsz = first_layer.keys.shape[0]

        evict_cache = cls(model, batch_size=bsz, n_sink=n_sink)
        evict_cache.key_cache = []
        evict_cache.value_cache = []
        for layer in cache.layers:
            evict_cache.key_cache.append(layer.keys)
            evict_cache.value_cache.append(layer.values)
            layer.keys = None
            layer.values = None
        evict_cache._seen_tokens = seen_tokens
        return evict_cache


    # ---- batch replication (post-compression) ----


    # ---- stack independent B=1 caches into one multi-batch cache ----
