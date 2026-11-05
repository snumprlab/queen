#!/usr/bin/env python3
"""Keep every GPU busy: one shared job queue, one worker per GPU.

`dispatch.py` shards ONE benchmark and waits for all of its shards. That is the right
shape when the shards are even, but it leaves GPUs idle twice: when a benchmark has
fewer problems than its shards can chew evenly (AIME's 30 problems over 8 shards give
some shards 4 and others 3), and again between benchmarks, where the whole fleet waits
for the slowest shard of the current one.

This runs the shards of SEVERAL benchmarks from a single queue. A GPU that finishes a
shard takes the next job immediately, whatever benchmark it belongs to, so two
benchmarks routinely run side by side. When the last shard of a benchmark lands, its
predictions are merged and scored right away, without waiting for anything else.

    python scripts/pool_dispatch.py \
        --jobs "lcb:512,math500:64" --gpus 0,1,2,3,4,5,6,7 --num_shards 8 \
        --run_prefix seed0_20260921 --seed 0 --n_samples_per_problem 1

GPUs already occupied by something else (another dispatch's shards, another user) are
left alone: a GPU is only taken once it has looked free for two consecutive polls.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from queen._bootstrap import bootstrap  # noqa: E402

bootstrap()

from queen.evaluation import metrics as mt  # noqa: E402
from queen.evaluation.runner import RunConfig  # noqa: E402

FREE_MIB = 2000          # a GPU under this is considered unused
POLL_SEC = 20


def gpu_memory():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    used = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        idx, mem = [x.strip() for x in line.split(",")]
        used[idx] = int(mem)
    return used


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", required=True,
                   help="benchmark:budget pairs, in the order they should be queued, "
                        "e.g. 'lcb:512,math500:64'")
    p.add_argument("--gpus", required=True)
    p.add_argument("--num_shards", type=int, default=8)
    p.add_argument("--run_prefix", required=True)
    p.add_argument("--output_dir", default="results")
    p.add_argument("--method", default="queen")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_samples_per_problem", type=int, default=1)
    p.add_argument("--skip_scoring", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Skip generations already written to a shard's predictions.jsonl. "
                        "Use this to pick an interrupted run back up.")
    p.add_argument("--lcb_tests", default="",
                   help="Directory holding LiveCodeBench's per-problem test-case JSONs. "
                        "The scorer reads it from $LIVECODEBENCH_TESTS and defaults to a "
                        "path inside this repo that does not ship the (3.7 GB) files, so "
                        "scoring LCB without this fails on the first problem.")
    args = p.parse_args()

    import os
    if args.lcb_tests:
        os.environ["LIVECODEBENCH_TESTS"] = args.lcb_tests
        print(f"[pool] LIVECODEBENCH_TESTS={args.lcb_tests}", flush=True)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    specs = []
    for item in args.jobs.split(","):
        bench, budget = item.split(":")
        specs.append((bench.strip(), int(budget)))

    queue = [(b, bud, s) for b, bud in specs for s in range(args.num_shards)]
    remaining = {(b, bud): args.num_shards for b, bud in specs}
    log_root = Path(args.output_dir) / "logs"

    print(f"[pool] {len(queue)} job(s) over GPU(s) {','.join(gpus)}: "
          + ", ".join(f"{b}@{bud}x{args.num_shards}" for b, bud in specs), flush=True)

    running = {}                 # gpu -> (proc, handle, bench, budget, shard)
    free_streak = {g: 0 for g in gpus}
    failures = []

    def run_id_for(budget):
        return f"{args.run_prefix}_b{budget}"

    def launch(gpu, bench, budget, shard):
        rid = run_id_for(budget)
        log_dir = log_root / rid
        log_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "run.py"),
               "--benchmark", bench, "--method", args.method, "--device", "cuda:0",
               "--shard_id", str(shard), "--num_shards", str(args.num_shards),
               "--output_dir", args.output_dir, "--run_id", rid,
               "--skip_scoring", "True",
               "--target_size", str(budget), "--seed", str(args.seed),
               "--n_samples_per_problem", str(args.n_samples_per_problem)]
        if args.resume:
            cmd += ["--resume", "True"]
        import os
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        handle = open(log_dir / f"{bench}_shard{shard}.log", "w")
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT,
                                env=env, cwd=str(REPO_ROOT))
        print(f"[pool] {time.strftime('%H:%M:%S')} {bench} shard {shard} "
              f"(budget {budget}) -> GPU {gpu}", flush=True)
        return proc, handle

    def merge_and_score(bench, budget):
        rid = run_id_for(budget)
        base = RunConfig(benchmark=bench, method=args.method, target_size=budget,
                         output_dir=args.output_dir, run_id=rid,
                         num_shards=args.num_shards, seed=args.seed,
                         n_samples_per_problem=args.n_samples_per_problem)
        records = []
        for shard in range(args.num_shards):
            cfg = RunConfig(**{**base.__dict__, "shard_id": shard})
            path = cfg.results_dir() / "predictions.jsonl"
            if not path.exists():
                print(f"[pool] WARNING: no predictions for {bench} shard {shard}",
                      flush=True)
                continue
            records.extend(mt.load_records(path))
        records.sort(key=lambda r: r["index"])

        merged_dir = (Path(args.output_dir) /
                      "__".join([bench, "merged", args.method, base.budget_tag]) / rid)
        merged_dir.mkdir(parents=True, exist_ok=True)
        with open(merged_dir / "predictions.jsonl", "w") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[pool] merged {len(records)} prediction(s) -> {merged_dir}", flush=True)
        if args.skip_scoring:
            return
        # Scoring must never take the pool down with it: the generations are already on
        # disk and can be scored again, but jobs still queued would never run. LCB in
        # particular fails immediately when its test-case directory is not where the
        # scorer expects, and that is worth surviving.
        try:
            metrics = mt.score(bench, records, cache_path=merged_dir / "scored.jsonl")
        except Exception as exc:  # noqa: BLE001
            print(f"[pool] {bench} @ budget {budget}: SCORING FAILED ({type(exc).__name__}: "
                  f"{exc}). Predictions are intact at {merged_dir}; score them separately "
                  f"with scripts/score.py.", flush=True)
            return
        with open(merged_dir / "metrics.json", "w") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"[pool] {bench} @ budget {budget}: {json.dumps(metrics)}", flush=True)

    while queue or running:
        # reap
        for gpu, (proc, handle, bench, budget, shard) in list(running.items()):
            if proc.poll() is None:
                continue
            handle.close()
            del running[gpu]
            free_streak[gpu] = 0
            if proc.returncode != 0:
                failures.append((bench, shard, proc.returncode))
                print(f"[pool] {bench} shard {shard} FAILED (exit {proc.returncode})",
                      flush=True)
            else:
                print(f"[pool] {time.strftime('%H:%M:%S')} {bench} shard {shard} done",
                      flush=True)
            remaining[(bench, budget)] -= 1
            if remaining[(bench, budget)] == 0:
                merge_and_score(bench, budget)

        # place
        if queue:
            used = gpu_memory()
            for gpu in gpus:
                if not queue:
                    break
                if gpu in running:
                    continue
                if used.get(gpu, 10 ** 9) < FREE_MIB:
                    free_streak[gpu] += 1
                else:
                    free_streak[gpu] = 0
                    continue
                # Two consecutive free polls: a shard that is exiting can read as free
                # for one poll while its context is still being torn down.
                if free_streak[gpu] < 2:
                    continue
                bench, budget, shard = queue.pop(0)
                running[gpu] = (*launch(gpu, bench, budget, shard), bench, budget, shard)
        time.sleep(POLL_SEC)

    print(f"[pool] all jobs finished{'' if not failures else f'; FAILURES: {failures}'}",
          flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
