"""Triton scoring kernels.

`fused_varlen_score_argmax` computes, for every key in the flattened cache, the max
attention logit over all scoring queries AND the index of the query that achieved it
("the claim") in one pass. The claim is what the coverage penalty needs, and getting
it from the same kernel is why QueEn needs no separate O(L^2) redundancy pass.
"""
from queen.kernels.score_argmax import (
    fused_varlen_score_argmax,
    warmup_fused_kernels,
)

__all__ = ["fused_varlen_score_argmax", "warmup_fused_kernels"]
