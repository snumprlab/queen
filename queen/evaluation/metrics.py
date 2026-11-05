"""Scoring.

AIME25 / MATH-500 take the LAST `\\boxed{...}` of a generation (balanced braces, so
answers such as `\\frac{1}{2}` or `\\sqrt{3}` are extracted whole), normalise light LaTeX
variation (`\\dfrac` vs `\\frac`, `\\left`/`\\right`, `\\text{}`, degrees, percent,
thousands separators, ...), and accept the answer when it matches the gold answer as a
string or, for scalars and tuples, when sympy finds the two equal. This is the grader
behind the reported MATH-500 numbers. `answered` counts how many generations produced a
box at all, which separates "wrong answer" from "never finished reasoning" (the failure
mode that dominates when a KV budget is too tight).

The sympy step parses text the model wrote (`sympy.parsing.sympy_parser.parse_expr`
evaluates its input), so only score generations you produced yourself, as with
LiveCodeBench below.

LiveCodeBench is scored by executing the official test cases, via the LCB scorer
vendored under `lcb/utils/`.
"""
from __future__ import annotations

import functools
import json
import re
import signal
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

_SYMPY_TIMEOUT_S = 3


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
def extract_boxed(text: Optional[str]) -> Optional[str]:
    """Content of the last `\\boxed{...}`, with balanced braces.

    None if there is no box, or if the generation was cut off inside it.
    """
    if text is None:
        return None
    text = str(text)
    i = text.rfind("boxed{")
    if i < 0:
        return None
    start = j = i + len("boxed{")
    depth = 1
    while j < len(text):
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:j]
        j += 1
    return None


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #
_STRIP = ["\\left", "\\right", "\\!", "\\,", "\\;", "\\ ", "$", "\\$", "~"]


def normalize_answer(s: Optional[str]) -> Optional[str]:
    """Remove LaTeX variation that does not change the value of an answer."""
    if s is None:
        return None
    s = str(s).strip()
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\s*\{([^{}]*)\}", r"\1", s)
    for t in _STRIP:
        s = s.replace(t, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"(\d),(\d\d\d)\b", r"\1\2", s)          # 1,000 -> 1000
    s = s.replace(" ", "").rstrip(".")
    s = re.sub(r"\\+$", "", s)
    if s.startswith("{") and s.endswith("}") and s.count("{") == 1:
        s = s[1:-1]
    return s


# --------------------------------------------------------------------------- #
# equivalence
# --------------------------------------------------------------------------- #
class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _latex_to_expr(s: str) -> str:
    """Small LaTeX -> sympy-parsable string converter (fractions, roots, powers, pi)."""
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    for _ in range(4):  # nested fractions / roots
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]+)\}", r"((\2)**(1/\1))", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt(\d+)", r"sqrt(\1)", s)
    s = s.replace("^", "**")
    s = re.sub(r"\*\*\{([^{}]+)\}", r"**(\1)", s)
    s = re.sub(r"(\d)\(", r"\1*(", s)
    s = re.sub(r"(\d)(sqrt|pi)", r"\1*\2", s)
    s = re.sub(r"\)(\d|sqrt|pi|\()", r")*\1", s)
    s = s.replace("\\", "")
    return s


def _split_top(s: str) -> List[str]:
    """Split a tuple/list body on top-level commas."""
    out, depth, cur = [], 0, []
    for c in s:
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        if c == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    out.append("".join(cur))
    return out


def _sym_equal(a: str, b: str) -> bool:
    import sympy
    from sympy.parsing.sympy_parser import parse_expr

    # SIGALRM bounds sympy.simplify, which can hang on pathological input. It is only
    # available in the main thread; elsewhere the comparison runs without a bound.
    use_alarm = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    if use_alarm:
        prev = signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(_SYMPY_TIMEOUT_S)
    try:
        ea, eb = parse_expr(_latex_to_expr(a)), parse_expr(_latex_to_expr(b))
        return bool(sympy.simplify(ea - eb) == 0)
    except Exception:
        return False
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev)


@functools.lru_cache(maxsize=None)
def is_equivalent(pred: Optional[str], gold: Optional[str]) -> bool:
    """True if the extracted answer `pred` matches `gold`.

    Cached: the runner re-scores every finished generation after each new one.
    """
    if pred is None or gold is None:
        return False
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p == g:
        return True
    if p is None or g is None or not p or not g:
        return False
    # tuples / intervals element-wise
    if p[:1] in "([" and g[:1] in "([" and p[-1:] in ")]" and g[-1:] in ")]":
        if p[0] == g[0] and p[-1] == g[-1]:
            pp, gg = _split_top(p[1:-1]), _split_top(g[1:-1])
            if len(pp) == len(gg) and len(pp) > 1:
                return all(is_equivalent(x, y) for x, y in zip(pp, gg))
    if any(t in p or t in g for t in ["begin{", "matrix", "text{"]):
        return False
    return _sym_equal(p, g)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def score_math(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Answer accuracy, plus per-subject / per-level breakdowns when present.

    `records` are the rows written by the runner: {answer, prediction, meta: {...}}.
    """
    total = len(records)
    if total == 0:
        return {"correct": 0, "answered": 0, "accuracy": 0.0, "total": 0}

    correct = 0
    answered = 0
    by_subject: Dict[str, List[int]] = defaultdict(list)
    by_level: Dict[str, List[int]] = defaultdict(list)

    for rec in records:
        text = rec.get("prediction", "")
        hit = int(is_equivalent(extract_boxed(text), str(rec.get("answer"))))
        correct += hit
        answered += int("boxed{" in str(text))
        meta = rec.get("meta") or {}
        if meta.get("subject") is not None:
            by_subject[str(meta["subject"])].append(hit)
        if meta.get("level") is not None:
            by_level[str(meta["level"])].append(hit)

    metrics: Dict[str, Any] = {
        "correct": correct,
        "answered": answered,
        "accuracy": correct / total,
        "total": total,
    }
    if by_subject:
        metrics["per_subject"] = {
            k: {"correct": sum(v), "total": len(v), "accuracy": sum(v) / len(v)}
            for k, v in sorted(by_subject.items())
        }
    if by_level:
        metrics["per_level"] = {
            k: {"correct": sum(v), "total": len(v), "accuracy": sum(v) / len(v)}
            for k, v in sorted(by_level.items())
        }
    return metrics


def score_lcb(records: List[Dict[str, Any]], cache_path: Path) -> Dict[str, Any]:
    """pass@1 on LiveCodeBench by executing each generation against its test cases.

    Only the post-`</think>` part of a generation is handed to the scorer, matching the
    LCB reference protocol: the reasoning trace is not the submission.

    Running this executes model-generated code in subprocesses. Use a sandbox if you did
    not produce the generations yourself.
    """
    from queen.evaluation.lcb.utils.scorer import compute_scores

    jobs = []
    for rec in records:
        gen = rec["prediction"]
        parts = gen.split("\n</think>\n\n", 1)
        jobs.append({
            **{k: rec["meta"][k] for k in
               ("global_id", "question_id", "contest_id", "contest_date", "tests")},
            "gen": [parts[1] if len(parts) > 1 else gen],
            "sample_idx": rec.get("sample_idx", 0),
        })

    pass1 = compute_scores(jobs, str(cache_path))
    return {
        "pass@1": pass1,
        "n_problems": len({j["global_id"] for j in jobs}),
        "n_generations": len(jobs),
    }


def score(benchmark: str, records: List[Dict[str, Any]], *,
          cache_path: Optional[Path] = None) -> Dict[str, Any]:
    if benchmark == "lcb":
        if cache_path is None:
            raise ValueError("cache_path is required to score LiveCodeBench")
        return score_lcb(records, cache_path)
    return score_math(records)


def load_records(path: Path) -> List[Dict[str, Any]]:
    """Read a predictions.jsonl written by the runner."""
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
