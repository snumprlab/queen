#!/usr/bin/env python3
"""Multi-GPU shard launcher.

Splits a benchmark across GPUs, runs one `scripts/run.py` per shard as its own process,
then merges the shard predictions and scores the union.

Each shard is pinned with `CUDA_VISIBLE_DEVICES`, so a shard always sees its GPU as
`cuda:0`. Nothing is installed and no environment variable leaks outside the child
processes.

Examples
--------
    # eight shards over GPUs 4-7 (two waves)
    python scripts/dispatch.py --benchmark aime25 --gpus 4,5,6,7 --num_shards 8

    # one shard per GPU, skip scoring (score later with scripts/score.py)
    python scripts/dispatch.py --benchmark lcb --gpus 4,5 --num_shards 2 --skip_scoring

Extra `--key value` flags are forwarded verbatim to `scripts/run.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from queen._bootstrap import bootstrap  # noqa: E402

bootstrap()

from queen.evaluation import metrics as mt  # noqa: E402
from queen.evaluation.runner import RunConfig  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", default="aime25", choices=("aime25", "math500", "lcb"))
    p.add_argument("--method", default="queen", choices=("queen", "fullkv"))
    p.add_argument("--gpus", default="", help="Comma-separated GPU ids. Default: all visible.")
    p.add_argument("--num_shards", type=int, default=0, help="Default: one shard per GPU.")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--run_id", default="", help="Shared id so shards land side by side.")
    p.add_argument("--log_dir", default="", help="Default: <output_dir>/logs/<run_id>.")
    p.add_argument("--skip_scoring", action="store_true", help="Merge only; do not score the union.")
    p.add_argument("--dry_run", action="store_true")
    args, extra = p.parse_known_args()
    return args, extra


def resolve_gpus(spec: str) -> list[str]:
    if spec:
        return [g.strip() for g in spec.split(",") if g.strip()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return [g.strip() for g in visible.split(",") if g.strip()]
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True
        ).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"could not detect GPUs ({exc}); pass --gpus explicitly")


def extra_value(extra: list[str], flag: str, default):
    for i, arg in enumerate(extra):
        if arg == flag:
            return extra[i + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    return default


def main():
    args, extra = parse_args()
    gpus = resolve_gpus(args.gpus)
    num_shards = args.num_shards or len(gpus)
    run_id = args.run_id or uuid.uuid4().hex[:12]
    log_dir = Path(args.log_dir) if args.log_dir else Path(args.output_dir) / "logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[dispatch] {args.benchmark} / {args.method} | {num_shards} shard(s) "
        f"over GPU(s) {','.join(gpus)} | run_id={run_id}",
        flush=True,
    )

    defaults = RunConfig.__dataclass_fields__
    target_size = int(extra_value(extra, "--target_size", defaults["target_size"].default))
    model = extra_value(extra, "--model", defaults["model"].default)

    pending = list(range(num_shards))
    running: list[tuple[int, subprocess.Popen, object, str, str]] = []
    free = list(gpus)
    failures: list[int] = []

    def launch(shard_id: int, gpu: str):
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run.py"),
            "--benchmark",
            args.benchmark,
            "--method",
            args.method,
            "--device",
            "cuda:0",
            "--shard_id",
            str(shard_id),
            "--num_shards",
            str(num_shards),
            "--output_dir",
            args.output_dir,
            "--run_id",
            run_id,
            "--skip_scoring",
            "True",
            *extra,
        ]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        log_path = log_dir / f"shard{shard_id}.log"
        if args.dry_run:
            print(f"[dry-run] GPU {gpu}: {' '.join(cmd)}", flush=True)
            return None
        handle = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env, cwd=str(REPO_ROOT))
        print(f"[dispatch] shard {shard_id} -> GPU {gpu} (log: {log_path})", flush=True)
        return proc, handle, str(log_path)

    while pending or running:
        while pending and free:
            shard_id = pending.pop(0)
            gpu = free.pop(0)
            launched = launch(shard_id, gpu)
            if launched is None:
                free.append(gpu)
                continue
            proc, handle, log_path = launched
            running.append((shard_id, proc, handle, gpu, log_path))
        if not running:
            break
        time.sleep(5)
        for entry in list(running):
            shard_id, proc, handle, gpu, log_path = entry
            if proc.poll() is None:
                continue
            handle.close()
            running.remove(entry)
            free.append(gpu)
            if proc.returncode == 0:
                print(f"[dispatch] shard {shard_id} finished", flush=True)
            else:
                failures.append(shard_id)
                print(f"[dispatch] shard {shard_id} FAILED (exit {proc.returncode}); " f"see {log_path}", flush=True)

    if args.dry_run:
        return
    if failures:
        raise SystemExit(f"[dispatch] {len(failures)} shard(s) failed: {sorted(failures)}")

    base = RunConfig(
        benchmark=args.benchmark,
        method=args.method,
        model=model,
        target_size=target_size,
        output_dir=args.output_dir,
        run_id=run_id,
        num_shards=num_shards,
    )
    records = []
    for shard_id in range(num_shards):
        cfg = RunConfig(**{**base.__dict__, "shard_id": shard_id})
        path = cfg.results_dir() / "predictions.jsonl"
        if not path.exists():
            print(f"[dispatch] WARNING: no predictions for shard {shard_id} ({path})", flush=True)
            continue
        records.extend(mt.load_records(path))
    if not records:
        raise SystemExit(f"[dispatch] no predictions to merge for run_id={run_id}")
    records.sort(key=lambda r: r["index"])

    merged_dir = Path(args.output_dir) / "__".join([args.benchmark, "merged", args.method, base.budget_tag]) / run_id
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_path = merged_dir / "predictions.jsonl"
    with open(merged_path, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[dispatch] merged {len(records)} prediction(s) -> {merged_path}", flush=True)

    if args.skip_scoring:
        return
    metrics = mt.score(args.benchmark, records, cache_path=merged_dir / "scored.jsonl")
    with open(merged_dir / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
