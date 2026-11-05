"""Memory-optimized flatten update for EvictCacheBatch.

The stock `EvictCacheBatch._update_flatten_buffered` keeps a PERSISTENT
double-buffer per (layer, is_key): two full-size flat tensors, only one live at
a time. At B=23 / cache~3328 that idle scratch is ~11 GB held throughout decode
(2 buffers × 2 (k/v) × 36 layers), which is the dominant baseline that pushes
the recompression peak over the 48 GB ceiling.

`apply_fresh_alloc()` replaces that method with a fresh allocation per call (no
persistent scratch), so the old cache buffer is freed immediately and only ONE flat
copy per (layer, is_key) stays resident (~11 GB reclaimed). The interleave index math
is byte-identical to the stock method, so compression decisions / generated tokens are
unchanged. Per-token realloc churn is absorbed by
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
"""
import torch

from queen.cache.evict_cache_batch import EvictCacheBatch

_ORIG_UPDATE = EvictCacheBatch._update_flatten_buffered


def _update_flatten_fresh(self, cache, new_kv, slot_lens, layer_idx, is_key):
    """Fresh-allocation interleaved insert (no persistent double buffer).

    Identical interleave layout to EvictCacheBatch._update_flatten_buffered;
    only the destination tensor is allocated fresh (freeing the old cache and
    eliminating the idle double-buffer)."""
    if new_kv.dtype != cache.dtype:
        new_kv = new_kv.to(cache.dtype)

    n_slots = len(slot_lens)
    dim = new_kv.size(-1)
    q_len = new_kv.size(0) // n_slots
    total_old = cache.size(0)
    new_total_len = total_old + n_slots * q_len
    device = cache.device

    dst = torch.empty(new_total_len, dim, dtype=cache.dtype, device=device)

    slot_lens_i64 = slot_lens.to(torch.int64)
    # Old token t in slot s -> position t + s*q_len (each prior slot inserts q_len).
    slot_ids = torch.repeat_interleave(
        torch.arange(n_slots, device=device, dtype=torch.int64),
        slot_lens_i64,
    )
    old_positions = torch.arange(total_old, device=device, dtype=torch.int64)
    dst_old = old_positions + slot_ids * q_len
    dst.index_copy_(0, dst_old, cache)

    cu_old = torch.cat([
        torch.zeros(1, dtype=torch.int64, device=device),
        slot_lens_i64.cumsum(0),
    ])
    slot_offsets = torch.arange(n_slots, device=device, dtype=torch.int64) * q_len
    new_starts = cu_old[1:] + slot_offsets
    new_positions = (
        new_starts[:, None]
        + torch.arange(q_len, device=device, dtype=torch.int64)[None, :]
    ).reshape(-1)
    dst.index_copy_(0, new_positions, new_kv)

    return dst


def apply_fresh_alloc():
    """Install the fresh-alloc `_update_flatten_buffered` (reclaims ~11 GB idle scratch).

    Idempotent; it only rebinds the class method."""
    EvictCacheBatch._update_flatten_buffered = _update_flatten_fresh
    print("[evict_cache_opt] fresh-alloc _update_flatten_buffered installed on "
          "EvictCacheBatch (persistent double-buffer disabled)", flush=True)


def restore_default_alloc():
    """Put the stock double-buffered `_update_flatten_buffered` back."""
    EvictCacheBatch._update_flatten_buffered = _ORIG_UPDATE
