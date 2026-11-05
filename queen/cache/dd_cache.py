"""DDCache: EvictCacheBatch + a separate pre-allocated decode-dense buffer.

During decode, new KV goes into a small dense buffer [B, H_kv, interval, D]
(O(1) in-place write) instead of re-flattening the whole flat cache every token.
The flat base cache (key_cache/value_cache, from the last recompression) is left
UNCHANGED during decode. Before each recompression, `merge_to_flat()` folds the
dense tokens back into the flat CSR layout (one re-flatten, amortized over
`interval` tokens), after which the existing scoring/reprune runs unchanged.

Attention reads flat-base (varlen) + dense (regular) and merges by LSE — see
dd_attention.py. This removes the per-token O(N) re-flatten (the O(N^2) decode
bottleneck) and the 2x double-buffer, keeping low memory AND high speed.
"""
import torch

from queen.cache.evict_cache_batch import EvictCacheBatch


class DDCache(EvictCacheBatch):
    """EvictCacheBatch with a decode-dense buffer. Promote an existing flat
    EvictCacheBatch via `cache.__class__ = DDCache; cache.dd_init(interval)`."""

    def dd_init(self, interval: int):
        n = len(self.key_cache)
        B, H, D = self.batch_size, self.n_heads_kv, self.key_cache[0].size(-1)
        dev, dt = self.key_cache[0].device, self.key_cache[0].dtype
        self._dd_interval = interval
        self._dd_len = 0                       # shared across layers (lockstep decode)
        # Pre-allocated dense buffers [B, H, interval, D] per layer.
        self._dk = [torch.empty(B, H, interval, D, device=dev, dtype=dt) for _ in range(n)]
        self._dv = [torch.empty(B, H, interval, D, device=dev, dtype=dt) for _ in range(n)]
        self._dd_D = D

    def append_decode(self, key_states, value_states, layer_idx):
        """key/value_states: [B, H_kv, 1, D] (post-RoPE new token). O(1) write."""
        t = self._dd_len
        self._dk[layer_idx][:, :, t, :] = key_states[:, :, 0, :]
        self._dv[layer_idx][:, :, t, :] = value_states[:, :, 0, :]
        # Mirror flat update()'s position bookkeeping: seen_tokens grows on layer 0
        # (so the model computes the correct cache_position/RoPE for the next token).
        if layer_idx == 0:
            self._seen_tokens += 1
        # advance the shared dense counter once per decode step (on the last layer)
        if layer_idx == len(self.key_cache) - 1:
            self._dd_len = t + 1

    def dense_kv(self, layer_idx):
        """Return current dense K,V as [B, dd_len, H_kv, D] for flash_attn_func."""
        t = self._dd_len_for_read()
        k = self._dk[layer_idx][:, :, :t, :].transpose(1, 2)   # [B, t, H, D]
        v = self._dv[layer_idx][:, :, :t, :].transpose(1, 2)
        return k, v

    def _dd_len_for_read(self):
        # During a decode step, layers 0..N-1 read BEFORE the last layer advances
        # _dd_len; the just-written token is at index _dd_len, so read includes it.
        return self._dd_len + 1

    def merge_to_flat(self):
        """Fold dense tokens into the flat CSR cache (one re-flatten), then reset
        dense. After this the cache is a plain flat EvictCacheBatch again."""
        t = self._dd_len
        if t == 0:
            return
        B, H = self.batch_size, self.n_heads_kv
        for layer_idx in range(len(self.key_cache)):
            # new tokens per slot, batch-major: slot s = b*H+h contributes t tokens.
            dk = self._dk[layer_idx][:, :, :t, :].reshape(-1, self._dd_D)  # [B*H*t, D]
            dv = self._dv[layer_idx][:, :, :t, :].reshape(-1, self._dd_D)
            slot_lens = self.info["len_k"][layer_idx] + self.info["offset"][layer_idx]
            self.key_cache[layer_idx] = self._update_flatten_buffered(
                self.key_cache[layer_idx], dk, slot_lens, layer_idx, True)
            self.value_cache[layer_idx] = self._update_flatten_buffered(
                self.value_cache[layer_idx], dv, slot_lens, layer_idx, False)
            # bookkeeping: offset grows by t (matches what per-token prepare() did)
            self.info["offset"][layer_idx] = self.info["offset"][layer_idx] + t
            cu_head = self.info["cu_head"]
            self.info["cu_len_k"][layer_idx] = (
                self.info["cu_len_k"][layer_idx] + t * cu_head
            ).to(torch.int32)
        self._dd_len = 0
