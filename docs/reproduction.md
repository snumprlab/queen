# Reproduction guide

Every command below assumes the repository root as the working directory. Nothing needs
to be installed — the entrypoints set up their own import paths.

## Main table — default budget

QueEn versus the uncompressed reference on all three benchmarks:

```bash
bash scripts/experiments/run_all_default.sh "4,5,6,7"
```

or one cell at a time:

```bash
python scripts/dispatch.py --benchmark aime25  --method queen --gpus 4,5,6,7
python scripts/dispatch.py --benchmark aime25  --method fullkv    --gpus 4,5,6,7
python scripts/dispatch.py --benchmark math500 --method queen --gpus 4,5,6,7
python scripts/dispatch.py --benchmark lcb     --method queen --gpus 4,5,6,7
```

The default budget is `target_size=2048` (per KV head); override with `--target_size`.
Generation length and samples per problem default to the paper's per-benchmark protocol
(AIME: 32K tokens, 8 samples; MATH500: 16K, 1; LiveCodeBench: 16K, 1). All generations
use temperature 0.6, and the cache is compressed back to the budget every 256 decoded
tokens. QueEn also applies top-k 20 and top-p 0.95, the same settings as the Full-KV
baseline; `--compressed_sampling temperature` samples from the temperature-scaled
distribution alone. Pass the flags only to deviate.

## Accuracy vs. budget

```bash
bash scripts/experiments/run_sweep.sh aime25 "4,5,6,7"
```

Sweeps that benchmark's grid in `queen/configs/shared/budgets.yaml`
(AIME/LCB: 512–3072; MATH500: 64–512 — its answers are short, so it stays accurate at
budgets where the others have collapsed).

## Other models

```bash
python scripts/dispatch.py --benchmark aime25 --gpus 4,5,6,7 \
    --model Qwen/Qwen3-14B
python scripts/dispatch.py --benchmark aime25 --gpus 4,5,6,7 \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B
python scripts/dispatch.py --benchmark aime25 --gpus 4,5,6,7 \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
```

## Ablations

This repository implements the full method only; the switches behind the paper's
ablation tables are not included. The pool-size sweep (`S`, MATH500, Qwen3-8B, budget 512)
needs only the hyperparameter flag:

```bash
python scripts/run.py --benchmark math500 --method queen \
    --target_size 512 --window_reuse_size 4
```

## Multi-seed runs

The paper reports AIME as the mean over 8 seeds, i.e. 8 samples per problem. The default
(`n_samples_per_problem=8`) draws the same number of samples in a single run. To run the
seed-wise protocol instead:

```bash
for SEED in 0 1 2 3 4 5 6 7; do
  python scripts/dispatch.py --benchmark aime25 --gpus 4,5,6,7 \
      --n_samples_per_problem 1 --seed "$SEED"
done
```

Each seed writes its own `run_id` directory, so nothing is overwritten.

## Resuming

Runs append predictions as they complete. After an interruption:

```bash
python scripts/run.py --benchmark aime25 --method queen \
    --run_id <the id printed earlier> --resume True
```

## Scoring separately

Generation and scoring can be split — useful for LiveCodeBench, whose scorer executes
model-generated code. Scoring needs the test cases, fetched once with
`scripts/prepare_lcb_tests.py`:

```bash
python scripts/prepare_lcb_tests.py
python scripts/dispatch.py --benchmark lcb --gpus 4,5,6,7 --skip_scoring
python scripts/score.py --benchmark lcb --path results/lcb__merged__queen__budget2048/<run_id>
```

## Throughput and memory

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/bench_throughput.py \
    --method queen --model Qwen/Qwen3-8B \
    --batch_size 1 --prefill_len 256 --decode_len 16384 --budget 3072 --interval 256
```

A short prompt with a very long decode, so the KV cache — not the prompt — dominates
memory. Run `--method fullkv` for the uncompressed reference. Batch sizes are scanned
across separate invocations (one process per batch size) so an OOM at `B=N` cannot
poison the measurement at `B=N-1`; OOM is caught and reported rather than raised.

### Batching

`--batch_size N` with `--cache buffered`: decode tokens land in a small buffer and are
folded into the per-head variable-length flat cache once per interval.
`--cache flat` is single-sequence only.

The prompt is prefilled in one forward over `[B, L]`, which is what a server does and
what the TriAttention benchmark does, so the activation peak counts toward the max batch.
The prefill passes `logits_to_keep=1`. Without it the prefill materialises a
`[B, prefill_len, vocab]` logits tensor whose last row is the only one ever read — 2.5 GB
at B=48 — and it lands inside the peak that decides the max batch.

### Finding the max batch

The reported max is the largest batch that completes the full 16,384-token decode, with
a real CUDA OOM observed at batch+1. Scan **downwards** from a batch that is clearly too
large: an OOM aborts in a minute or two while a completed run takes 25–45, so descending
pays for one long run per budget and gets the confirming OOM for free as the step above
the first success. Ascending from below costs a long run at every step.

```bash
for B in $(seq 60 -1 20); do
  CUDA_VISIBLE_DEVICES=7 PYTORCH_ALLOC_CONF=expandable_segments:True \
  python scripts/bench_throughput.py --method queen --batch_size $B \
      --budget 3072 --cache buffered --out sweep.jsonl
done   # stop at the first line without "OOM"
```

`PYTORCH_ALLOC_CONF=expandable_segments:True` is part of the protocol, not a detail —
without it fragmentation costs several batch positions.

Measured on the reference machine (A6000 48 GB, Qwen3-8B, budget 3072): QueEn B=46
(523.7 tok/s); Full-KV B=13 (122 tok/s).
