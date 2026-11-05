# Results

Numbers and figures on this page are from the paper. This repository implements
**QueEn and the Full-KV reference**; SnapKV, R-KV, BeaconKV and TriAttention were run
from their official implementations with their recommended hyperparameters.

## Accuracy vs. KV budget

![results](assets/results.png)

*QueEn compared with state-of-the-art eviction methods across KV cache budgets
(decoding-time compression). Rows: Qwen3-1.7B / 8B / 14B. Gray dashed: Full KV.*

AIME 2025 and LiveCodeBench are evaluated at budgets 512–3072 and MATH500 at 64–512.
The maximum generation length is 32K tokens for AIME and 16K for MATH500 and
LiveCodeBench.

### AIME 2025 (30 problems, mean over 8 seeds)

| Method | 512 | 1024 | 2048 | 3072 |
|---|---|---|---|---|
| **Qwen3-1.7B** — *uncompressed 35.8* | | | | |
| SnapKV | 1.2 | 10.4 | 18.8 | 24.6 |
| R-KV | 2.1 | 5.8 | 16.3 | 22.9 |
| BeaconKV | 2.9 | 10.0 | 25.0 | 33.8 |
| TriAttention | 7.1 | 12.9 | 24.2 | 34.6 |
| **QueEn** | **23.3** | **29.6** | **30.0** | **36.7** |
| **Qwen3-8B** — *uncompressed 67.1* | | | | |
| SnapKV | 1.2 | 10.0 | 24.6 | 37.1 |
| R-KV | 4.6 | 11.7 | 26.2 | 36.2 |
| BeaconKV | 6.7 | 15.0 | 43.8 | 59.6 |
| TriAttention | 7.5 | 19.6 | 42.1 | 48.8 |
| **QueEn** | **35.8** | **48.3** | **54.2** | **63.8** |
| **Qwen3-14B** — *uncompressed 71.2* | | | | |
| SnapKV | 2.9 | 11.2 | 27.1 | 40.4 |
| R-KV | 5.8 | 16.3 | 30.4 | 46.7 |
| BeaconKV | 9.2 | 17.9 | 55.4 | 67.1 |
| TriAttention | 10.4 | 16.2 | 40.4 | 55.4 |
| **QueEn** | **41.7** | **54.6** | **62.9** | **67.5** |

### MATH500 (500 problems, single generation)

| Method | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| **Qwen3-1.7B** — *uncompressed 80.8* | | | | |
| SnapKV | 4.0 | 10.2 | 31.4 | 53.8 |
| R-KV | 3.4 | 13.0 | 34.4 | 52.6 |
| BeaconKV | 7.2 | 17.4 | 37.2 | 59.4 |
| TriAttention | 19.0 | 40.0 | 54.8 | 65.0 |
| **QueEn** | **59.6** | **65.8** | **73.6** | **76.8** |
| **Qwen3-8B** — *uncompressed 89.2* | | | | |
| SnapKV | 6.0 | 12.8 | 31.0 | 55.8 |
| R-KV | 5.0 | 15.0 | 30.4 | 61.6 |
| BeaconKV | 10.2 | 32.8 | 49.6 | 63.8 |
| TriAttention | 15.8 | 34.2 | 50.2 | 66.2 |
| **QueEn** | **62.6** | **71.6** | **77.4** | **83.2** |
| **Qwen3-14B** — *uncompressed 90.8* | | | | |
| SnapKV | 3.6 | 10.6 | 32.8 | 60.2 |
| R-KV | 4.6 | 15.6 | 45.0 | 66.2 |
| BeaconKV | 19.2 | 30.6 | 51.0 | 69.8 |
| TriAttention | 23.4 | 46.4 | 59.6 | 70.6 |
| **QueEn** | **66.6** | **74.0** | **80.0** | **82.8** |

### LiveCodeBench v5 (279 problems, pass@1, single generation)

| Method | 512 | 1024 | 2048 | 3072 |
|---|---|---|---|---|
| **Qwen3-1.7B** — *uncompressed 29.4* | | | | |
| SnapKV | 6.5 | 12.2 | 19.0 | 27.6 |
| R-KV | 8.6 | 13.6 | 19.0 | 23.3 |
| BeaconKV | 13.6 | 19.0 | 23.7 | 28.3 |
| TriAttention | 9.7 | 18.6 | 26.2 | 29.0 |
| **QueEn** | **20.8** | **23.7** | **26.9** | **31.5** |
| **Qwen3-8B** — *uncompressed 49.1* | | | | |
| SnapKV | 7.9 | 17.9 | 35.5 | 39.1 |
| R-KV | 12.9 | 25.8 | 33.7 | 42.7 |
| BeaconKV | 22.9 | 32.6 | 41.2 | 48.0 |
| TriAttention | 10.4 | 24.0 | 35.5 | 41.9 |
| **QueEn** | **38.0** | **44.4** | **47.7** | **49.8** |
| **Qwen3-14B** — *uncompressed 57.3* | | | | |
| SnapKV | 12.9 | 23.3 | 38.7 | 50.5 |
| R-KV | 18.6 | 27.6 | 36.2 | 48.7 |
| BeaconKV | 24.0 | 35.8 | 48.0 | 55.6 |
| TriAttention | 13.6 | 29.7 | 46.6 | 51.6 |
| **QueEn** | **43.0** | **49.5** | **52.7** | **55.9** |

### Additional models: DeepSeek-R1-Distill Llama-8B and Qwen-7B

AIME 2025:

| Method | 512 | 1024 | 2048 | 3072 |
|---|---|---|---|---|
| **DeepSeek-R1-Distill-Llama-8B** — *uncompressed 30.4* | | | | |
| SnapKV | 5.8 | 14.2 | 21.2 | 26.2 |
| R-KV | 19.2 | 29.2 | 31.3 | 35.8 |
| BeaconKV | 18.3 | 30.0 | 31.2 | 34.2 |
| TriAttention | 20.0 | 27.9 | 32.9 | 31.2 |
| QueEn | 32.1 | 32.9 | 35.0 | 37.5 |
| **DeepSeek-R1-Distill-Qwen-7B** — *uncompressed 43.3* | | | | |
| SnapKV | 7.5 | 20.4 | 29.2 | 35.0 |
| R-KV | 11.7 | 24.2 | 30.4 | 33.3 |
| BeaconKV | 16.7 | 22.9 | 32.5 | 35.7 |
| TriAttention | 17.1 | 27.1 | 33.8 | 36.7 |
| QueEn | 28.3 | 29.2 | 35.4 | 36.7 |

MATH500:

| Method | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| **DeepSeek-R1-Distill-Llama-8B** — *uncompressed 82.6* | | | | |
| SnapKV | 8.8 | 20.4 | 42.2 | 63.4 |
| R-KV | 11.8 | 38.4 | 66.0 | 77.8 |
| BeaconKV | 30.4 | 56.8 | 74.8 | 81.2 |
| TriAttention | 33.4 | 52.0 | 68.4 | 76.4 |
| QueEn | 71.8 | 72.6 | 76.8 | 80.6 |
| **DeepSeek-R1-Distill-Qwen-7B** — *uncompressed 85.4* | | | | |
| SnapKV | 8.0 | 19.4 | 42.0 | 65.0 |
| R-KV | 8.4 | 24.2 | 53.8 | 69.4 |
| BeaconKV | 28.8 | 54.2 | 68.8 | 79.6 |
| TriAttention | 25.2 | 52.0 | 68.4 | 78.2 |
| QueEn | 69.8 | 76.4 | 82.6 | 83.0 |

LiveCodeBench:

| Method | 512 | 1024 | 2048 | 3072 |
|---|---|---|---|---|
| **DeepSeek-R1-Distill-Llama-8B** — *uncompressed 39.8* | | | | |
| SnapKV | 11.5 | 17.9 | 30.5 | 31.9 |
| R-KV | 21.1 | 30.5 | 38.4 | 35.5 |
| BeaconKV | 22.9 | 31.5 | 37.3 | 37.6 |
| TriAttention | 12.2 | 25.4 | 36.2 | 35.8 |
| QueEn | 31.5 | 31.9 | 38.7 | 39.4 |
| **DeepSeek-R1-Distill-Qwen-7B** — *uncompressed 38.4* | | | | |
| SnapKV | 8.2 | 15.1 | 23.7 | 28.7 |
| R-KV | 11.5 | 21.1 | 33.0 | 35.5 |
| BeaconKV | 16.1 | 27.2 | 29.0 | 34.4 |
| TriAttention | 10.0 | 24.4 | 35.1 | 35.1 |
| QueEn | 29.4 | 29.7 | 39.1 | 39.8 |

## Efficiency

Qwen3-8B, a 256-token input, a 16,384-token decode, budget B=3072 and a compression
interval of 256 on a single A6000 48 GB GPU. The maximum batch is the largest batch for
which the full decode completes, confirmed by exceeding GPU memory at batch+1.

| | Full-KV | TriAttention | BeaconKV | QueEn† | **QueEn** |
|---|---|---|---|---|---|
| Max batch | 13 | 21 | 56 | 10 | **46** |
| Throughput (tok/s) | 122 | 234.9 | 367.8 | 178.4 | **523.7** |

† QueEn without batch-scalable reuse scheduling, so the query pool and the full
query-by-key attention matrix stay on the GPU.

At its maximum batch QueEn reaches 4.3× the throughput of Full-KV and 2.2× that of
TriAttention. The gain does not come from the larger batch alone: at TriAttention's
maximum batch (b=21) QueEn decodes at 360.9 against 234.9 tok/s (1.54×) with 30.27
against 47.42 GB of peak memory, and at b=46 BeaconKV reaches 347.4 against 523.7 tok/s.

**Where the larger batch comes from.** At a fixed budget QueEn and TriAttention store the
same KV cache (0.453 GB per sequence at B=3072); the difference is the temporary memory
used during compression. Peak memory grows linearly with the batch size:

| Peak memory during compression (GB) | b=4 | b=8 | b=12 | b=16 | Slope (GB per sequence) |
|---|---|---|---|---|---|
| QueEn | 18.88 | 21.36 | 23.83 | 26.30 | 0.618 |
| TriAttention | 22.30 | 28.19 | 34.09 | 39.99 | 1.474 |

Beyond the 0.453 GB of KV cache, compression adds 0.165 GB per sequence for QueEn against
1.021 GB for TriAttention (6.2×), because tiled scoring never materialises the full
query-by-key score tensor.

**Per-compression latency** (b=1, B=1024, 256-token question):

| Latency (ms) | QueEn | w/o query reuse | Δ |
|---|---|---|---|
| Query refinement | 61.5 | 61.4 | +0.1 |
| Scoring | 40.9 | 33.1 | +7.8 |
| Cache rebuild | 49.8 | 49.6 | +0.2 |
| Query fetching | 10.3 | 0.6 | +9.7 |
| End-to-end total | 146.9 | 130.0 | +16.9 |
| Query vectors | 512 | 32 | 16× |

Query reuse adds about 13% to one compression cycle, which runs once every 256 decoding
steps. Timing the stages separately requires a device synchronisation after each one, so
the stages sum slightly above the end-to-end total.

## Ablations

Qwen3-8B; MATH500 at B=128 and LiveCodeBench at B=1024 unless noted.

**Components.**

| Refine | Reuse | MATH500 | LCB |
|:--:|:--:|---|---|
| ✓ | ✓ | **71.6** | **44.4** |
| ✗ | ✓ | 62.4 | 34.8 |
| ✓ | ✗ | 11.0 | 22.9 |
| ✗ | ✗ | 10.4 | 21.1 |

Query reuse accounts for most of the gain, while query refinement alone provides only
marginal gains but becomes far more effective when combined with reuse.

**Single-KV restriction.** Each question query retains at most its top-k KV pairs; k=1 is
the setting used in QueEn.

| | MATH500 | LCB |
|---|---|---|
| **QueEn (k=1)** | **71.6** | **44.4** |
| k=2 | 71.2 | 44.4 |
| k=3 | 70.4 | 43.7 |
| w/o restriction | 68.6 | 40.5 |

**Layer-wise diversity selection vs. FIFO pool** (pool size S=8 in both).

| Benchmark | QueEn | FIFO pool | Δ |
|---|---|---|---|
| AIME 2025 (B=2048) | 54.2 | 47.1 | +7.1 |
| MATH500 (B=128) | 71.6 | 70.4 | +1.2 |
| LiveCodeBench (B=1024) | 44.4 | 42.7 | +1.7 |

**Hyperparameter sensitivity.** Defaults in bold.

| Pool size S | 2 | 4 | **8** | 16 |
|---|---|---|---|---|
| MATH500 (%), Qwen3-8B, B=512 | 78.0 | 82.0 | **83.2** | 83.6 |

| Window length E | 16 | **32** | 64 | 128 |
|---|---|---|---|---|
| LongBench avg. (%), Qwen3-14B, 10% budget | 49.00 | **49.72** | 49.47 | 49.29 |

The E sweep uses prefill-time compression on LongBench, which is not part of this
repository.

---

# Reading your own results

## Where things land

```
results/<benchmark>__<model>__<method>__budget<N>/<run_id>/
    config.json         every setting the run used, with defaults resolved
    predictions.jsonl   one row per generation
    metrics.json        the score
    scored.jsonl        LiveCodeBench only: per-test execution results
```

Sharded runs additionally produce `...__shard<i>of<n>/<run_id>/` directories; the
dispatcher merges them into `<benchmark>__merged__<method>__budget<N>/<run_id>/`.

## What a prediction row contains

| Field | Meaning |
|---|---|
| `index`, `sample_idx` | Problem position in the benchmark, and which draw. |
| `prediction` | The full generation, reasoning trace included. |
| `answer` | Gold answer (null for LiveCodeBench, which is scored by execution). |
| `n_generated` | Tokens produced. |
| `n_compressions` | Compression events for this generation — 1 dense + N sparse. |
| `prefill_len` | Prompt length in cache tokens. |
| `elapsed_s`, `tokens_per_s` | Wall-clock throughput for this generation. |

`n_compressions` is worth watching: if it is 0, the generation never exceeded
`target_size` and that sample says nothing about compression quality. This happens easily
on short MATH500 problems at a large budget.

## Metrics

**AIME 2025 / MATH500.** The content of the last `\boxed{...}` (balanced braces), after
light LaTeX normalisation, must equal the gold answer as a string or, for scalars and
tuples, be equal to it under sympy (`queen/evaluation/metrics.py`).

- `accuracy` — the headline number; with 8 samples per problem (AIME) this is the mean pass@1.
- `answered` — how many generations produced a box at all. The gap between `answered` and
  `total` separates *wrong* from *never finished*: under a tight budget models lose earlier
  results and re-derive them forever, running out of tokens instead of answering. A method
  can look bad on `accuracy` for either reason, and they call for opposite fixes.
- `per_subject` / `per_level` — MATH500 breakdowns.

**LiveCodeBench v5.** `pass@1`, micro-averaged over generations. Only the post-`</think>`
part of a generation is submitted, matching the LCB protocol.

## Comparing budgets fairly

`target_size` is per KV head, so total KV memory is
`target_size × num_kv_heads × num_layers`. Two methods are comparable only at equal
`target_size` *and* equal model. Methods that count budget per layer, or report a
compression ratio against a different denominator, are not directly comparable — convert
to retained tokens first.

