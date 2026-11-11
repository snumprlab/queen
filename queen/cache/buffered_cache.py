import torch

from queen.cache.evict_cache import EvictCache


class BufferedEvictCache(EvictCache):
    def init_decode_buffer(self, interval: int):
        n = len(self.key_cache)
        B, H, D = self.batch_size, self.n_heads_kv, self.key_cache[0].size(-1)
        dev, dt = self.key_cache[0].device, self.key_cache[0].dtype
        self._buffer_len = 0
        self._dk = [torch.empty(B, H, interval, D, device=dev, dtype=dt) for _ in range(n)]
        self._dv = [torch.empty(B, H, interval, D, device=dev, dtype=dt) for _ in range(n)]
        self._buffer_dim = D

    def append_decode(self, key_states, value_states, layer_idx):
        t = self._buffer_len
        self._dk[layer_idx][:, :, t, :] = key_states[:, :, 0, :]
        self._dv[layer_idx][:, :, t, :] = value_states[:, :, 0, :]
        if layer_idx == 0:
            self._seen_tokens += 1
        if layer_idx == len(self.key_cache) - 1:
            self._buffer_len = t + 1

    def dense_kv(self, layer_idx):
        t = self._buffer_len_for_read()
        k = self._dk[layer_idx][:, :, :t, :].transpose(1, 2)
        v = self._dv[layer_idx][:, :, :t, :].transpose(1, 2)
        return k, v

    def _buffer_len_for_read(self):
        return self._buffer_len + 1

    def merge_to_flat(self):
        t = self._buffer_len
        if t == 0:
            return
        for layer_idx in range(len(self.key_cache)):
            dk = self._dk[layer_idx][:, :, :t, :].reshape(-1, self._buffer_dim)
            dv = self._dv[layer_idx][:, :, :t, :].reshape(-1, self._buffer_dim)
            slot_lens = self.info["len_k"][layer_idx] + self.info["offset"][layer_idx]
            self.key_cache[layer_idx] = self._update_flatten_buffered(
                self.key_cache[layer_idx], dk, slot_lens, layer_idx, True
            )
            self.value_cache[layer_idx] = self._update_flatten_buffered(
                self.value_cache[layer_idx], dv, slot_lens, layer_idx, False
            )
            self.info["offset"][layer_idx] = self.info["offset"][layer_idx] + t
            cu_head = self.info["cu_head"]
            self.info["cu_len_k"][layer_idx] = (self.info["cu_len_k"][layer_idx] + t * cu_head).to(torch.int32)
        self._buffer_len = 0

    def _update_flatten_buffered(self, cache, new_kv, slot_lens, layer_idx, is_key):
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
        slot_ids = torch.repeat_interleave(
            torch.arange(n_slots, device=device, dtype=torch.int64),
            slot_lens_i64,
        )
        old_positions = torch.arange(total_old, device=device, dtype=torch.int64)
        dst_old = old_positions + slot_ids * q_len
        dst.index_copy_(0, dst_old, cache)

        cu_old = torch.cat(
            [
                torch.zeros(1, dtype=torch.int64, device=device),
                slot_lens_i64.cumsum(0),
            ]
        )
        slot_offsets = torch.arange(n_slots, device=device, dtype=torch.int64) * q_len
        new_starts = cu_old[1:] + slot_offsets
        new_positions = (new_starts[:, None] + torch.arange(q_len, device=device, dtype=torch.int64)[None, :]).reshape(
            -1
        )
        dst.index_copy_(0, new_positions, new_kv)

        return dst
