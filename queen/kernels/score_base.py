"""Pass 1 of the fused varlen score kernel: per (h, g, q_block), iterate K tiles with
an online softmax to get lse[h, g, q]. Pass 2 (max and argmax per key) lives in
`score_argmax.py`.

Each program does substantial matmul (BLOCK_Q × BLOCK_K via tl.dot) for high
GPU utilization.
"""

import triton
import triton.language as tl


# ─── Pass 1: LSE per (h, g, q) via tile-based online softmax ──────
@triton.jit
def _lse_kernel(
    Q_ptr, K_ptr, starts_ptr, lens_ptr, LSE_ptr,
    G: tl.constexpr, Qlen: tl.constexpr, D: tl.constexpr,
    scale,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_qblk = tl.program_id(2)

    ks = tl.load(starts_ptr + pid_h)
    hlen = tl.load(lens_ptr + pid_h)

    q_offs = pid_qblk * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_mask = q_offs < Qlen
    d_range = tl.arange(0, D)

    # Q[h, g, q_offs, :]  → [BLOCK_Q, D]
    q_base = ((pid_h * G + pid_g) * Qlen + q_offs)[:, None] * D + d_range[None, :]
    Q_block = tl.load(Q_ptr + q_base, mask=q_mask[:, None], other=0.0)

    if hlen <= 0:
        out_off = (pid_h * G + pid_g) * Qlen + q_offs
        tl.store(LSE_ptr + out_off, -float("inf"), mask=q_mask)
        return

    m = tl.full([BLOCK_Q], -float("inf"), tl.float32)
    l = tl.zeros([BLOCK_Q], tl.float32)

    n_kblk = tl.cdiv(hlen, BLOCK_K)
    for kb in range(n_kblk):
        k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < hlen
        # K_flat[ks + k_offs, :] → [BLOCK_K, D]
        k_base = (ks + k_offs)[:, None] * D + d_range[None, :]
        K_block = tl.load(K_ptr + k_base, mask=k_mask[:, None], other=0.0)
        # s = Q_block @ K_block^T  → [BLOCK_Q, BLOCK_K]
        s = tl.dot(Q_block, tl.trans(K_block), out_dtype=tl.float32) * scale
        s = tl.where(k_mask[None, :], s, -float("inf"))
        s = tl.where(q_mask[:, None], s, -float("inf"))

        m_new = tl.maximum(m, tl.max(s, axis=1))
        # exp(s - m_new[:, None])
        s_exp = tl.exp(s - m_new[:, None])
        s_exp = tl.where(k_mask[None, :], s_exp, 0.0)
        s_exp = tl.where(q_mask[:, None], s_exp, 0.0)
        l = l * tl.exp(m - m_new) + tl.sum(s_exp, axis=1)
        m = m_new

    lse = m + tl.log(l)
    out_off = (pid_h * G + pid_g) * Qlen + q_offs
    tl.store(LSE_ptr + out_off, lse, mask=q_mask)
