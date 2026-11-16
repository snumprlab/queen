<div align="center">

# QueEn: Query Enrichment for KV Cache Eviction in Long Reasoning

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/downloads/)

*Match full-KV accuracy on long reasoning with 5.2× less KV memory, without training or calibration.*

</div>

## Highlights

- **4.1× higher throughput** and **5.2× less KV memory** than Full KV on LiveCodeBench, at the same accuracy (Qwen3-8B)
- **Little decoding-length inflation** under compression, where other eviction methods generate substantially longer outputs
- **Two hyperparameters** (`E`=32, `S`=8), fixed across every benchmark and model; nothing is trained or calibrated

<p align="center">
  <img src="docs/assets/tradeoff.png" width="92%">
</p>
<p align="center"><i>Accuracy-efficiency trade-offs on LiveCodeBench (Qwen3-8B).</i></p>

## How It Works

KV cache eviction can be framed as retrieval: the cached KV is the corpus, and the goal is
to retrieve the KV pairs that future decoding will need. Most eviction methods score the
cache with the queries of a short observation window at the sequence tail. These queries
have two limitations: under causal masking each one is conditioned only on its prefix
within the window, and together they cover only the recent context. QueEn enriches the
scoring queries:

- **Intra-window query refinement** encodes the window again once it is complete, so the
  refined query of each window token reflects the whole window.
- **Cross-context query reuse** keeps refined queries from past windows, selected
  layer-wise for diversity, together with the question query, so scoring also covers
  earlier reasoning steps and the global reasoning objective.
- **Batch-scalable reuse scheduling** keeps the reused queries in host memory and scores
  them in tiles, so the larger query set does not limit the servable batch.

## Documentation

- [Method](docs/method.md) -- what each module does and why
- [Reproduction Guide](docs/reproduction.md) -- commands for every table and figure
- [Full Results](docs/results.md) -- accuracy-vs-budget curves, ablations, output format

## Setup

QueEn itself is not installed — the entrypoints put this repository and the pinned
kvpress on `sys.path` for their own process only, so nothing in the environment is
modified and any other project sharing it keeps using its own `kvpress`. What you do
need is an environment with the right torch/flash-attn pair.

To create one from scratch:

```bash
conda create -n queen python=3.10
conda activate queen

pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

Order matters. `flash-attn` compiles against the torch that is already installed, so it
has to come last and with build isolation off; installing it in the same pass as torch
picks up a different torch inside the isolated build and the resulting extension fails
to import at runtime.

Then download this repository and run every command below from its root.

### The environment the reported numbers came from

| | |
|---|---|
| GPU | NVIDIA RTX A6000 48 GB (47.65 GiB usable) |
| Driver / CUDA | 580.95.05 / 12.8 |
| Python | 3.10.19 |
| torch | 2.9.1+cu128 |
| transformers | 4.57.3 |
| triton | 3.6.0 |
| flash-attn | 2.7.4.post1 |

`requirements.txt` pins every other package to the version actually used, except triton:
a new install gets 3.5.1, the version torch 2.9.1 requires. `environment.yml` creates the
conda environment. Both describe a **new** environment — neither touches an existing one.

Two of these matter beyond bookkeeping:

- **flash-attn is required, not optional.** The variable-length attention path calls
  `flash_attn_varlen_func` directly; without it the per-head variable-length cache
  cannot be read and the batched benchmarks will not run.
- **triton is required.** Scoring runs in a fused Triton kernel. It is JIT-compiled on
  the first compression of each process (~450 ms), which is why per-compression timings
  must not be taken from the first event.

### Reproducing without matching the GPU

Accuracy results are model- and seed-determined and reproduce on any GPU with enough
memory. Throughput and max-batch numbers are specific to the A6000 48 GB above: they are
reported as "largest batch that completes a 16,384-token decode, with a measured OOM at
batch+1", so a different card gives different batch sizes. Fixed-batch throughput at a
batch that fits on both cards is the portable comparison.

## Quick Start

```bash
python scripts/run.py \
    --benchmark aime25 \
    --method queen \
    --model Qwen/Qwen3-8B \
    --target_size 2048
```

Shard a benchmark across GPUs, then merge and score:

```bash
python scripts/dispatch.py --benchmark lcb --gpus 4,5,6,7 --num_shards 8
```

Python API:

```python
from queen._bootstrap import bootstrap; bootstrap()
from queen import build_press, generate, GenerationConfig

press = build_press("queen")          # None for the Full-KV baseline
result = generate(model, tokenizer, tokens, press,
                  target_size=2048, compression_interval=256,
                  cfg=GenerationConfig(max_new_tokens=32000))
```

## Benchmarks

AIME 2025 and MATH500 are downloaded from HuggingFace on first run. The LiveCodeBench v5
prompts ship with the repository; its test cases (279 files, 3.7 GB) do not. Fetch them
once before scoring:

```bash
python scripts/prepare_lcb_tests.py
```

They go to `queen/evaluation/lcb/test_cases/`. To keep them elsewhere, pass `--out DIR`
and set `LIVECODEBENCH_TESTS=DIR` when scoring.

Per-benchmark settings below are applied automatically; override them only for ablations.

| Benchmark | Problems | Draws | Max new tokens | Metric |
|-----------|----------|-------|----------------|--------|
| `aime25` | 30 | 8 | 32K | exact match on the final integer answer; mean pass@1 over 8 samples |
| `math500` | 500 | 1 | 16K | last `\boxed{}`, symbolic equivalence up to LaTeX formatting |
| `lcb` | 279 | 1 | 16K | pass@1 by executing the official tests |

Scoring LiveCodeBench executes model-generated code. Run it only where you are willing to
execute untrusted code, or pass `--skip_scoring` and score later with `scripts/score.py`.

## Supported Models

| Model | HuggingFace ID | Status |
|-------|---------------|--------|
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` | Verified |
| Qwen3-8B | `Qwen/Qwen3-8B` | Verified |
| Qwen3-14B | `Qwen/Qwen3-14B` | Verified |
| DeepSeek-R1-Distill-Llama-8B | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | Verified |
| DeepSeek-R1-Distill-Qwen-7B | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | Verified |

## Results

### Accuracy vs. KV budget (Qwen3-8B)

| Method | AIME 512 | AIME 3072 | LCB 512 | LCB 3072 |
|--------|----------|-----------|---------|----------|
| SnapKV | 1.2 | 37.1 | 7.9 | 39.1 |
| R-KV | 4.6 | 36.2 | 12.9 | 42.7 |
| BeaconKV | 6.7 | 59.6 | 22.9 | 48.0 |
| TriAttention | 7.5 | 48.8 | 10.4 | 41.9 |
| **QueEn** | **35.8** | **63.8** | **38.0** | **49.8** |
| *Uncompressed* | *67.1* | *67.1* | *49.1* | *49.1* |

### Throughput (Qwen3-8B, 256-token input, 16,384-token decode, B=3072, A6000 48 GB)

Each method at its own maximum batch: the largest batch that completes the full decode,
with batch+1 exceeding GPU memory.

| | Full-KV | TriAttention | BeaconKV | **QueEn** |
|---|---|---|---|---|
| Max batch | 13 | 21 | 56 | **46** |
| Throughput (tok/s) | 122 | 234.9 | 367.8 | **523.7** |

QueEn reaches 4.3× the throughput of Full-KV and 2.2× that of TriAttention. At
TriAttention's maximum batch (b=21) it decodes at 360.9 against 234.9 tok/s with 30.27
against 47.42 GB of peak memory.

See [docs/results.md](docs/results.md) for accuracy across all models and budgets, the
efficiency analysis, the ablations, and how to read the output files.

> All baselines are run from their official implementations with their recommended
> hyperparameters.

## Configuration Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--target_size` | `2048` | KV budget: tokens retained **per head**; total KV = `target_size x kv_heads x layers` |
| `--compression_interval` | `256` | Decoded tokens between re-compressions |
| `--refinement_size` | `32` | Query refinement length `E` |
| `--window_reuse_size` | `8` | Window-query pool size `S` |
| `--max_new_tokens` | `0` | `0` = the benchmark's paper setting |
| `--compressed_sampling` | `top_p_top_k` | QueEn's decoding: `top_p_top_k` applies `--temperature` (`0.6`), `--top_k` (`20`) and `--top_p` (`0.95`), the same settings as the Full-KV baseline; `temperature` samples from `softmax(logits / T)` alone |
| `--n_samples_per_problem` | `0` | `0` = the benchmark's paper setting |
| `--num_samples` / `--sample_ids` | all | Subset the benchmark |
| `--shard_id` / `--num_shards` | `0 / 1` | Multi-GPU sharding |
| `--resume` | `false` | Skip generations already written |

Every field of `RunConfig` is a flag; see `queen/evaluation/runner.py`.

## Repository Layout

```
queen/
    press.py            the method, one class on kvpress BasePress
    runtime.py          prefill -> decode -> periodic compression loop
    cache/              flattened per-head variable-length KV cache
    attention/          varlen FlashAttention path for that cache
    kernels/            Triton scoring kernels
    evaluation/         datasets, metrics, runner, bundled LCB scorer
scripts/                run.py, dispatch.py, score.py, prepare_lcb_tests.py, experiments/
third_party/kvpress/    pinned kvpress 0.5.4 (import source, never installed)
```

QueEn produces a *per-head* budget, which upstream kvpress cannot store -- it
emulates head-wise compression with fake keys that neutralise attention without shrinking
the cache. `queen/cache/` and `queen/attention/` supply the flattened cache and
its attention kernel; everything else comes from kvpress.

## Acknowledgements

Built on [kvpress](https://github.com/NVIDIA/kvpress) (NVIDIA, Apache-2.0). The
LiveCodeBench scorer under `queen/evaluation/lcb/utils/` is vendored from the
LiveCodeBench project.
