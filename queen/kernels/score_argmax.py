"""Fused varlen scoring: for every key, the max attention over all scoring queries AND
the index of the query that achieved it (the "claim").

Two passes with matmul tiling (a la FlashAttention): pass 1 (`_lse_kernel`, in
`score_base.py`) computes the per-query log-sum-exp over the keys; pass 2 tiles the
queries in blocks of `BLOCK_Q = 64` and keeps a running max and argmax per key, so the
full query-by-key attention matrix is never materialised. Tracking the argmax is one
extra compare on top of the max.
"""
import math
import torch
import triton
import triton.language as tl

from queen.kernels.score_base import _lse_kernel


# ─── Pass 2 (with argmax): max-per-K AND argmax-query-per-K ───────────
@triton.jit
def _maxK_argmax_kernel(
    Q_ptr, K_ptr, starts_ptr, lens_ptr, LSE_ptr, OUT_ptr, OUTIDX_ptr,
    G: tl.constexpr, Qlen: tl.constexpr, D: tl.constexpr,
    MaxHL,
    scale,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_kblk = tl.program_id(1)

    ks = tl.load(starts_ptr + pid_h)
    hlen = tl.load(lens_ptr + pid_h)

    k_offs = pid_kblk * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < hlen
    if hlen <= 0:
        return

    d_range = tl.arange(0, D)
    k_base = (ks + k_offs)[:, None] * D + d_range[None, :]
    K_block = tl.load(K_ptr + k_base, mask=k_mask[:, None], other=0.0)

    max_score = tl.zeros([BLOCK_K], tl.float32)
    max_qidx = tl.zeros([BLOCK_K], tl.int32)

    for g in range(G):
        n_qblk = tl.cdiv(Qlen, BLOCK_Q)
        for qb in range(n_qblk):
            q_offs = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
            q_mask = q_offs < Qlen
            q_base = ((pid_h * G + g) * Qlen + q_offs)[:, None] * D + d_range[None, :]
            Q_block = tl.load(Q_ptr + q_base, mask=q_mask[:, None], other=0.0)
            lse_off = (pid_h * G + g) * Qlen + q_offs
            LSE_block = tl.load(LSE_ptr + lse_off, mask=q_mask, other=0.0)

            s = tl.dot(Q_block, tl.trans(K_block), out_dtype=tl.float32) * scale
            w = tl.exp(s - LSE_block[:, None])
            w = tl.where(q_mask[:, None] & k_mask[None, :], w, 0.0)

            blk_max = tl.max(w, axis=0)                       # [BLOCK_K]
            blk_arg = tl.argmax(w, axis=0).to(tl.int32)       # [BLOCK_K] in [0, BLOCK_Q)
            glob_q = (g * Qlen + qb * BLOCK_Q) + blk_arg      # global query index in this head
            upd = blk_max > max_score
            max_qidx = tl.where(upd, glob_q, max_qidx)
            max_score = tl.where(upd, blk_max, max_score)

    out_off = pid_h * MaxHL + k_offs
    tl.store(OUT_ptr + out_off, max_score, mask=k_mask)
    tl.store(OUTIDX_ptr + out_off, max_qidx, mask=k_mask)


def fused_varlen_score_argmax(Q, K_flat, head_starts, head_lens, scale=None):
    """Max attention per key over all queries, and the argmax query index per key.
    Returns (out [H, max_hl] score, out_idx [H, max_hl] int32 claim)."""
    H, G, Qlen, D = Q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    max_hl = int(head_lens.max().item())

    LSE = torch.empty(H, G, Qlen, device=Q.device, dtype=torch.float32)
    out = torch.full((H, max_hl), float('-inf'), device=Q.device, dtype=Q.dtype)
    out_idx = torch.zeros((H, max_hl), device=Q.device, dtype=torch.int32)

    Q_c = Q.contiguous()
    K_c = K_flat.contiguous()
    starts_c = head_starts.to(torch.int64).contiguous()
    lens_c = head_lens.to(torch.int64).contiguous()
    BLOCK_Q = 64
    BLOCK_K = 64

    grid_lse = (H, G, triton.cdiv(Qlen, BLOCK_Q))
    _lse_kernel[grid_lse](Q_c, K_c, starts_c, lens_c, LSE,
                          G=G, Qlen=Qlen, D=D, scale=scale,
                          BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K)

    grid_max = (H, triton.cdiv(max_hl, BLOCK_K))
    _maxK_argmax_kernel[grid_max](Q_c, K_c, starts_c, lens_c, LSE, out, out_idx,
                                  G=G, Qlen=Qlen, D=D, MaxHL=max_hl, scale=scale,
                                  BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K)
    return out, out_idx


def warmup_fused_kernels(device, dtype=torch.bfloat16):
    """One-time Triton JIT warmup: compile _lse_kernel/_maxK_argmax_kernel with a tiny
    dummy call so the ~1s compile does NOT land on the first real recompression event.
    Call once after model load; per-event Qlen changes do not re-trigger the compile
    cost (verified empirically on the cost benchmark)."""
    # Realistic shapes (Qwen3-8B recompression: 8 KV heads x 4 groups, ~550+ pooled
    # queries, ~1280 keys/head). A tiny dummy left ~400ms of shape-specific first-call
    # cost on the first real event; matching the real spec removes it.
    H, G, Qlen, D = 8, 4, 576, 128
    head_lens = torch.full((H,), 1280, dtype=torch.long, device=device)
    head_starts = torch.arange(H, dtype=torch.long, device=device) * 1280
    Q = torch.randn(H, G, Qlen, D, device=device, dtype=dtype) * 0.1
    K = torch.randn(int(head_lens.sum().item()), D, device=device, dtype=dtype) * 0.1
    fused_varlen_score_argmax(Q, K, head_starts, head_lens)
    torch.cuda.synchronize(device)
