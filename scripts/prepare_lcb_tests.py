#!/usr/bin/env python3
"""Fetch the LiveCodeBench v5 test cases the scorer executes.

The prompts ship with this repository; the test cases (279 files, 3.7 GB) do not.

    python scripts/prepare_lcb_tests.py [--out DIR]

Files go to `queen/evaluation/lcb/test_cases/` by default. With a custom `--out`, set
`LIVECODEBENCH_TESTS=DIR` when scoring. Each file is checked against the md5 recorded in
`queen/evaluation/lcb/data/livecodebench_v5.jsonl`.
"""

import argparse
import base64
import hashlib
import json
import pickle
import zlib
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

LCB_DIR = Path(__file__).resolve().parents[1] / "queen" / "evaluation" / "lcb"


def decode_tests(raw: str) -> list:
    """Public tests are plain JSON; private tests may be compressed."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(LCB_DIR / "test_cases"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(LCB_DIR / "data" / "livecodebench_v5.jsonl", encoding="utf-8") as fh:
        records = {r["question_id"]: r for r in map(json.loads, fh) if r}

    dataset = load_dataset(
        "livecodebench/code_generation_lite", split="test", version_tag="release_v5", trust_remote_code=True
    )

    written = 0
    for row in tqdm(dataset, desc="test cases"):
        record = records.get(row["question_id"])
        if record is None:
            continue
        tests = decode_tests(row["public_test_cases"]) + decode_tests(row["private_test_cases"])
        sample = {
            "input_output": json.dumps(
                {
                    "inputs": [t["input"] for t in tests],
                    "outputs": [t["output"] for t in tests],
                    "fn_name": json.loads(row["metadata"]).get("func_name", None),
                }
            ),
        }
        md5 = hashlib.md5(json.dumps(sample).encode("utf-8")).hexdigest()
        if md5 != record["tests"]["md5"]:
            raise SystemExit(f"md5 mismatch for {row['question_id']}")
        with open(out / record["tests"]["fname"], "w") as fh:
            json.dump(sample, fh)
        written += 1

    if written != len(records):
        raise SystemExit(f"wrote {written} of {len(records)} problems")
    print(f"Wrote {written} test files to {out}")


if __name__ == "__main__":
    main()
