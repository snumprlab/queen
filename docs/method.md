# Method

## Eviction as retrieval

KV cache eviction keeps only the cache of important tokens; the central decision is which
ones. Framed as **retrieval**, the cached KV is the corpus and the goal is to retrieve the
KV pairs future decoding will need.

The mainstream approach, observation-window scoring, scores the cached keys with the
query vectors of a short window at the sequence tail and keeps the top ones. Eviction then
rests on three components: **the query used for scoring**, the signals from the cached
entries (keys and values), and the ranking strategy. Prior work has primarily focused on
the latter two, through key similarity, value-based corrections, budget allocation across
heads and layers, and chunk-level selection. Few works act on the query itself, although
it is what defines the importance of each KV pair.

## Two limitations of observation-window scoring

![motivation](assets/motivation.png)

**(a) Restricted query encoding.** Under causal masking, the query vector of each window
token is conditioned only on its prefix and cannot incorporate information that appears
later in the window.

**(b) Recency-biased retrieval.** The window contains only the most recent tokens, so the
scores favour recent KV pairs. Because eviction is repeated throughout decoding, KV pairs
from earlier contexts that later decoding still needs, including those of the question,
can be progressively evicted.

## QueEn: enriching the scoring queries

![overview](assets/overview.png)

**(c) QueEn** enriches the scoring queries with two components. **Intra-window query
refinement** addresses the first limitation; **cross-context query reuse**, over
past-window queries and the question query, addresses the second. **Batch-scalable reuse
scheduling** keeps the larger query set practical to serve.

### Intra-window query refinement

At each compression step, the `E` tokens of the observation window are fed again
immediately after the original window. Because the repeated window sits after the entire
original one, every refined query attends to the whole window, giving a bidirectional-like
encoding without architectural changes or fine-tuning.

Only the refined queries are kept for scoring; the keys and values this pass produces are
discarded, leaving the cache unchanged.

*Implementation:* `QueEnPress.score_queries_sparse` in `queen/press.py`; the
refinement input is built by `_build_refinement_ids`.

### Cross-context query reuse

Each layer `ℓ` and head `h` keeps a reusable query pool `P_ℓ,h` with up to `S` refined
past-window queries and the refined question query. Which windows to keep is decided per
layer and shared across heads, while each head keeps its own query vectors.

**Past-window queries: layer-wise diversity selection.** Every cycle appends the current
refined window query. When the pool reaches `S+1` window queries, the one with the highest
**redundancy** is dropped, where redundancy is the summed cosine similarity to all other
entries (each entry first averaged over its `E` window positions, then the similarity
averaged over heads). The selection runs independently at each layer, since queries that
are diverse at one layer may not be diverse at another.

The dropped entry may well be the *newcomer*: when a layer's queries barely move between
cycles, the arriving set is the redundant one. That is the point: the pool stays diverse
instead of collapsing onto the recent context.

*Implementation:* `_select_diverse_keep` and `_pairwise_similarity`.

**Question query and the single-KV restriction.** The question tokens are refined once, at
the first compression cycle (they are prepended to the repeated window), and their queries
join the pool. They are retained throughout decoding and exempt from diversity selection,
so the question keeps scoring the cache long after it has left the observation window.

Each question query retains at most one KV pair, its highest-scoring one, so that the
window queries can retain more KV pairs from the long reasoning trace. In the
implementation, each key is assigned to the query that attends to it most strongly; a key
assigned to a question query is demoted by `τ` unless it is the highest-scoring key
assigned to that query. We use `τ = 2`; any `τ > 1` gives the same result, because the
demotion only has to push a key below the retention threshold.

*Implementation:* `_claim_penalty`. The assignment ("claim") is the argmax query per key,
which the scoring kernel already computes — `queen/kernels/score_argmax.py` returns it
alongside the scores, so the restriction costs one modulo and one comparison rather than a
separate O(L²) redundancy pass.

### Batch-scalable reuse scheduling

Reusing past queries increases peak GPU memory, both for the query pools and for the
query-by-key attention matrix, and this overhead grows with the batch size. The query
pools are therefore kept in pinned host memory and fetched to the GPU only when a layer is
scored. The fetched queries then score the cache in tiles of 64, with only the current
tile's attention matrix on the GPU. The tiling is exact: each key's score is a maximum over
queries, so the running maximum across tiles equals the score over the full pool.

*Implementation:* `_offload` / `_fetch` in `queen/press.py`, and the Triton kernel in
`queen/kernels/score_argmax.py` (`BLOCK_Q = 64`).

## Unified scoring and eviction

At each cycle, stored queries are re-RoPE'd to positions starting at the current sequence
length, so an old query still attends naturally to tokens generated after it was formed.
A key's importance is the **maximum** attention it receives from any pooled query (under
GQA, across the query heads sharing its KV head). A single global ranking across all heads
and layers then trims the cache to exactly `B × kv_heads × layers`. The pool itself is
never evicted.

Because the ranking is global, heads end up with *different* retained lengths — which is
why this repository ships its own flattened cache (`queen/cache/`) and varlen
attention path (`queen/attention/`) rather than relying on kvpress's fake-key
emulation.

*Implementation:* `_exact_topk_mask` (global top-k; a plain `score > threshold` under-fills
whenever scores tie) and `recompress_cache_sparse`.

## Hyperparameters

The method has two hyperparameters, both fixed across every benchmark and model:

| | Symbol | Value | Flag |
|---|---|---|---|
| Refinement window length | `E` | 32 | `--refinement_size` |
| Pool size | `S` | 8 | `--window_reuse_size` |

The tile width of batch-scalable reuse scheduling is fixed at 64. Nothing is trained and
nothing is calibrated.
