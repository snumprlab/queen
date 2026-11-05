"""End-to-end evaluation: load model → generate per sample → write predictions → score.

One `RunConfig` covers all three benchmarks and both methods. Results land in

    <output_dir>/<benchmark>__<model>__<method>__budget<N>[__shard<i>of<n>]/<run_id>/
        config.json         the exact settings used
        predictions.jsonl   one row per sample, appended as it completes
        metrics.json        written at the end (and after every sample for math)
        scored.jsonl        LCB only: per-test execution results

Predictions are appended immediately, so an interrupted run keeps everything finished so
far and `--resume` will pick up from there.
"""
from __future__ import annotations

import gc
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from queen.evaluation import datasets as ds
from queen.evaluation import metrics as mt
from queen.runtime import METHODS, GenerationConfig, build_press, generate


# Per-benchmark settings from the paper's experimental protocol. A RunConfig field left
# at 0 picks up the entry for the chosen benchmark.
#
# `refinement_recent_tokens` is 32 for every benchmark: the refinement input is truncated
# to the refinement window (E=32), so larger values have no effect.
BENCHMARK_DEFAULTS = {
    "aime25":  {"max_new_tokens": 32000, "refinement_recent_tokens": 32, "n_samples_per_problem": 8},
    "math500": {"max_new_tokens": 16000, "refinement_recent_tokens": 32, "n_samples_per_problem": 1},
    "lcb":     {"max_new_tokens": 16000, "refinement_recent_tokens": 32, "n_samples_per_problem": 1},
}


@dataclass
class RunConfig:
    """Everything that defines a run. Serialised verbatim into `config.json`.

    Fields documented as "0 = paper default" are resolved from `BENCHMARK_DEFAULTS`.
    """

    benchmark: str = "aime25"
    method: str = "queen"
    model: str = "Qwen/Qwen3-8B"
    device: str = "cuda:0"

    # Compression budget
    target_size: int = 2048
    """Per-head token budget. This is the KV budget the paper reports; total KV is
    target_size x num_kv_heads x num_layers."""
    compression_interval: int = 256
    """Decoded tokens between successive re-compressions."""

    # QueEn hyper-parameters. The method has exactly two: E and S.
    refinement_size: int = 32
    """Refinement length E: the observation-window tokens that query refinement re-forwards."""
    window_reuse_size: int = 8
    """Pool size S: how many past-cycle query sets window-query reuse keeps per layer."""
    refinement_recent_tokens: int = 0
    """Recent decoded tokens offered to the press as probe source. 0 = the refinement window
    (32). Larger values are truncated to the refinement window when the probe is built."""

    # Generation
    max_new_tokens: int = 0
    """0 = paper default (32K for AIME, 16K for MATH500/LCB)."""
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    n_samples_per_problem: int = 0
    """Generations per problem. 0 = paper default (8 for AIME, 1 otherwise)."""

    # Sample selection
    num_samples: int = 0
    """0 = the whole benchmark."""
    start_sample: int = 0
    sample_ids: str = ""
    shard_id: int = 0
    num_shards: int = 1

    # Bookkeeping
    seed: int = 42
    output_dir: str = "results"
    run_id: str = ""
    resume: bool = False
    skip_scoring: bool = False
    verbose: bool = True
    data_path: str = ""

    def __post_init__(self):
        if self.benchmark not in ds.BENCHMARKS:
            raise ValueError(f"benchmark must be one of {ds.BENCHMARKS}, got {self.benchmark!r}")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if not 0 <= self.shard_id < self.num_shards:
            raise ValueError(f"shard_id {self.shard_id} out of range for {self.num_shards} shards")
        for field_name, value in BENCHMARK_DEFAULTS[self.benchmark].items():
            if getattr(self, field_name) == 0:
                setattr(self, field_name, value)

    @property
    def budget_tag(self) -> str:
        return "fullkv" if self.method == "fullkv" else f"budget{self.target_size}"

    def results_dir(self) -> Path:
        parts = [self.benchmark, self.model.replace("/", "--"), self.method, self.budget_tag]
        if self.num_shards > 1:
            parts.append(f"shard{self.shard_id}of{self.num_shards}")
        run_id = self.run_id or uuid.uuid4().hex[:12]
        return Path(self.output_dir) / "__".join(parts) / run_id


def _shard(samples: List[ds.Sample], shard_id: int, num_shards: int) -> List[ds.Sample]:
    """Round-robin so every shard sees a similar mix of easy and hard problems.

    Contiguous blocks would let one shard inherit all the long generations and dominate
    wall-clock; benchmarks are often ordered by difficulty.
    """
    return samples[shard_id::num_shards] if num_shards > 1 else samples


def run(cfg: RunConfig) -> Dict[str, Any]:
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    out_dir = cfg.results_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    with open(out_dir / "config.json", "w") as fh:
        json.dump(asdict(cfg), fh, indent=2)
    print(f"[queen] output: {out_dir}", flush=True)

    samples = ds.load_samples(cfg.benchmark,
                              data_path=Path(cfg.data_path) if cfg.data_path else None)
    samples = ds.select(samples, num_samples=cfg.num_samples,
                        start=cfg.start_sample, sample_ids=cfg.sample_ids)
    samples = _shard(samples, cfg.shard_id, cfg.num_shards)

    # AIME is 30 problems, so a single draw per problem has very wide error bars; the
    # paper averages the pass rate over 8 draws. Draws are the inner loop so that an
    # interrupted run still covers every problem at least once.
    jobs = [(s, draw) for s in samples for draw in range(cfg.n_samples_per_problem)]

    done: Dict[Any, Dict[str, Any]] = {}
    if cfg.resume and pred_path.exists():
        done = {(r["index"], r.get("sample_idx", 0)): r for r in mt.load_records(pred_path)}
        print(f"[queen] resuming: {len(done)} of {len(jobs)} already done", flush=True)
    todo = [(s, d) for s, d in jobs if (s.index, d) not in done]
    print(f"[queen] {cfg.benchmark} | {cfg.method} | {cfg.budget_tag} | "
          f"{len(samples)} problem(s) x {cfg.n_samples_per_problem} draw(s) = "
          f"{len(todo)} generation(s) to run", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, dtype="auto", attn_implementation="flash_attention_2",
    ).to(cfg.device)
    model.eval()

    gen_cfg = GenerationConfig(
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
    )

    for sample, draw in tqdm(todo, desc=f"{cfg.benchmark}/{cfg.method}"):
        # A fresh press per generation: it holds per-sequence state (question-query cache,
        # window-query pool, cache snapshots). Reusing one leaks GPU memory and, worse, would let
        # one problem's queries score another's keys.
        press = build_press(
            cfg.method,
            refinement_recent_tokens=cfg.refinement_recent_tokens,
            window_reuse_size=cfg.window_reuse_size,
            refinement_size=cfg.refinement_size,
        )
        tokens = ds.build_tokens(tokenizer, sample, model.device)
        query_text = tokenizer.decode(tokens[0], skip_special_tokens=True)

        t0 = time.perf_counter()
        result = generate(
            model, tokenizer, tokens, press,
            target_size=cfg.target_size,
            compression_interval=cfg.compression_interval,
            cfg=gen_cfg,
            query_text=query_text,
            verbose=cfg.verbose,
        )
        elapsed = time.perf_counter() - t0

        record = {
            "index": sample.index,
            "sample_idx": draw,
            "prompt": sample.prompt,
            "answer": sample.answer,
            "prediction": result.text,
            "meta": sample.meta,
            "n_generated": len(result.token_ids),
            "n_compressions": result.n_compressions,
            "prefill_len": result.prefill_len,
            "elapsed_s": round(elapsed, 2),
            "tokens_per_s": round(len(result.token_ids) / elapsed, 2) if elapsed else 0.0,
        }
        with open(pred_path, "a") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        done[(sample.index, draw)] = record

        if cfg.benchmark != "lcb":
            # Cheap to recompute, and makes a killed run still report something useful.
            with open(out_dir / "metrics.json", "w") as fh:
                json.dump(mt.score_math(list(done.values())), fh, indent=2)

        del press, tokens
        gc.collect()
        torch.cuda.empty_cache()

    records = mt.load_records(pred_path)
    if cfg.skip_scoring:
        print(f"[queen] scoring skipped; {len(records)} predictions at {pred_path}", flush=True)
        return {"skipped_scoring": True, "n_records": len(records)}

    metrics = mt.score(cfg.benchmark, records, cache_path=out_dir / "scored.jsonl")
    with open(out_dir / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"\n[queen] {cfg.benchmark} / {cfg.method} / {cfg.budget_tag}")
    print(json.dumps(metrics, indent=2))
    print(f"[queen] saved to {out_dir}", flush=True)
    return metrics
