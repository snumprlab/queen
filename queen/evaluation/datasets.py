"""Benchmark loading and prompt construction.

Three benchmarks, one interface. Each returns a list of `Sample`s carrying whatever the
scorer will later need in `meta`.

    aime25    AIME 2025, 30 competition problems     -> boxed answer, sympy equivalence
    math500   MATH-500                               -> boxed answer, sympy equivalence
    lcb       LiveCodeBench v5, 279 problems         -> pass@1 by executing tests

AIME/MATH-500 stream from HuggingFace on first use and are cached there afterwards. LCB
ships with the repository (`lcb/data/livecodebench_v5.jsonl`) because its records embed
the test cases the scorer executes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

BENCHMARKS = ("aime25", "math500", "lcb")

_HF_DATASETS = {
    "aime25": ("alessiodevoto/aime25", "test", "question", "answer"),
    "math500": ("alessiodevoto/math500", "test", "question", "answer"),
}

LCB_DATA = Path(__file__).resolve().parent / "lcb" / "data" / "livecodebench_v5.jsonl"


@dataclass
class Sample:
    """One evaluation item.

    `prompt` is the raw user turn; the chat template is applied later, by the runner, so
    that tokenisation stays in one place.
    """

    index: int
    prompt: str
    answer: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


def load_samples(benchmark: str, *, data_path: Optional[Path] = None) -> List[Sample]:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r} (expected one of {BENCHMARKS})")
    if benchmark == "lcb":
        return _load_lcb(data_path or LCB_DATA)
    return _load_hf(benchmark)


def _load_hf(benchmark: str) -> List[Sample]:
    from datasets import load_dataset

    repo, split, q_key, a_key = _HF_DATASETS[benchmark]
    df = load_dataset(repo, split=split).to_pandas()
    samples = []
    for i, row in df.iterrows():
        meta = {k: row[k] for k in ("subject", "level", "unique_id", "solution", "id")
                if k in df.columns}
        samples.append(Sample(index=int(i), prompt=str(row[q_key]),
                              answer=str(row[a_key]), meta=meta))
    return samples


def _load_lcb(path: Path) -> List[Sample]:
    if not path.exists():
        raise FileNotFoundError(f"LiveCodeBench data not found at {path}")
    samples = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            # `prompt` already carries the question, I/O format and starter code; the
            # remaining fields are what the scorer needs to run the tests.
            samples.append(Sample(
                index=i,
                prompt=row["prompt"],
                answer=None,
                meta={k: row[k] for k in
                      ("global_id", "question_id", "contest_id", "contest_date", "tests")},
            ))
    return samples


def select(samples: List[Sample], *, num_samples: int = 0, start: int = 0,
           sample_ids: str = "") -> List[Sample]:
    """Subset a benchmark: explicit ids win, else `[start : start + num_samples]`."""
    if sample_ids:
        wanted = [int(x) for x in str(sample_ids).split(",") if x.strip() != ""]
        by_index = {s.index: s for s in samples}
        missing = [i for i in wanted if i not in by_index]
        if missing:
            raise ValueError(f"sample_ids not present in benchmark: {missing}")
        return [by_index[i] for i in wanted]
    out = samples[start:] if start > 0 else samples
    return out[:num_samples] if num_samples > 0 else out


def build_tokens(tokenizer, sample: Sample, device):
    """Apply the model's chat template to one sample and move it to `device`."""
    messages = [{"role": "user", "content": sample.prompt}]
    tokens = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True)
    return tokens.to(device)
