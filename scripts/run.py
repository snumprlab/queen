#!/usr/bin/env python3
"""Single-GPU evaluation entrypoint.

No installation required — this script puts the repo (and the pinned kvpress under
`third_party/`) on `sys.path` itself, for this process only.

Examples
--------
    # QueEn on AIME25, per-head budget 2048
    python scripts/run.py --benchmark aime25 --method queen --target_size 2048

    # Full-KV reference on the same subset
    python scripts/run.py --benchmark aime25 --method fullkv --num_samples 30

    # LiveCodeBench, one shard of eight
    python scripts/run.py --benchmark lcb --shard_id 0 --num_shards 8

Every field of `queen.evaluation.runner.RunConfig` is a flag.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from queen._bootstrap import bootstrap  # noqa: E402

bootstrap()

from queen.evaluation.runner import RunConfig, run  # noqa: E402


def main(**kwargs):
    logging.basicConfig(stream=sys.stdout, format="%(message)s")
    logging.getLogger("queen").setLevel(logging.INFO)
    unknown = set(kwargs) - set(RunConfig.__dataclass_fields__)
    if unknown:
        valid = ", ".join(sorted(RunConfig.__dataclass_fields__))
        raise SystemExit(f"unknown option(s): {sorted(unknown)}\nvalid options: {valid}")
    return run(RunConfig(**kwargs))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
