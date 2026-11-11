#!/usr/bin/env python3
"""Score predictions that were generated earlier (e.g. with --skip_scoring).

    python scripts/score.py --benchmark lcb --path results/.../predictions.jsonl

Writes `metrics.json` next to the predictions (and `scored.jsonl` for LiveCodeBench).
Scoring LiveCodeBench executes model-generated code — run it somewhere you are willing
to execute untrusted code.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from queen._bootstrap import bootstrap  # noqa: E402

bootstrap()

from queen.evaluation import metrics as mt  # noqa: E402


def main(path: str, benchmark: str = "aime25"):
    pred_path = Path(path)
    if pred_path.is_dir():
        pred_path = pred_path / "predictions.jsonl"
    if not pred_path.exists():
        raise SystemExit(f"no predictions at {pred_path}")

    records = mt.load_records(pred_path)
    metrics = mt.score(benchmark, records, cache_path=pred_path.parent / "scored.jsonl")
    out = pred_path.parent / "metrics.json"
    with open(out, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
