"""Paired comparison of candidates on the tasks they all answered in one run.

Every candidate gets the same tasks, so the useful signal is where two of them
disagree. The unit is a distinct task: repeats are averaged first, because
asking the same question again adds little independent evidence.
"""

from __future__ import annotations

from math import sqrt
import re

from . import grading
from .runs import Run, trial_context

Z = 1.96  # 95%
MIN_TASKS = 5  # below this, as in the one-task retrieval suites, an interval says nothing


def task_key(trial: dict) -> tuple:
    """The same task across repeats. Legacy trials have no case name, only ids ending in -rN."""
    return trial.get("case") or re.sub(r"-r\d+$", "", trial["id"]), trial_context(trial)


def interval(better: float, worse: float, tasks: int) -> tuple[float, float]:
    """95% interval for a paired difference in pass rate (Bonett-Price adjusted Wald).

    It stays honest when candidates agree on every task: 14 ties still leave a
    wide interval, where a plain Wald or bootstrap interval would be zero wide.
    """
    n = tasks + 2
    up, down = (better + 1) / n, (worse + 1) / n
    margin = Z * sqrt((up + down - (up - down) ** 2) / n)
    return max(-1.0, up - down - margin), min(1.0, up - down + margin)


def compare(run: Run, alias: str, reference: str) -> dict | None:
    """alias against reference. Tasks either of them has no response for are left out."""
    scores: dict[tuple, list[tuple[bool, bool]]] = {}
    skipped = 0
    for trial in run.trials:
        if trial["kind"] == "throughput":
            continue
        records = [run.models[a].records.get(trial["id"]) for a in (alias, reference)]
        outcomes = [grading.grade(trial, r) if r else "missing" for r in records]
        if {"missing", "request_error"} & set(outcomes):
            skipped += 1
            continue
        scores.setdefault(task_key(trial), []).append(tuple(o == "passed" for o in outcomes))
    if not scores:
        return None
    rates = [[sum(column) / len(pairs) for column in zip(*pairs)] for pairs in scores.values()]
    better = sum(max(0.0, a - b) for a, b in rates)
    worse = sum(max(0.0, b - a) for a, b in rates)
    n = len(rates)
    low, high = interval(better, worse, n)
    return {
        "run_id": run.run_id, "alias": alias, "reference": reference, "tasks": n, "skipped_trials": skipped,
        "pass_pct": round(100 * sum(a for a, _ in rates) / n, 1),
        "reference_pass_pct": round(100 * sum(b for _, b in rates) / n, 1),
        "tasks_better": sum(a > b for a, b in rates), "tasks_worse": sum(a < b for a, b in rates),
        "difference_points": round(100 * (better - worse) / n, 1),
        "ci95_points": [round(100 * low, 1), round(100 * high, 1)],
        "verdict": "better" if low > 0 else "worse" if high < 0 else "no measurable difference",
    }


def compare_run(run: Run, order: list[str], reference: str | None = None) -> list[dict]:
    """Every candidate against reference, or against the largest one: the least quantized build in most families."""
    sizes = {a: run.models[a].size_bytes or 0 for a in order if a in run.models}
    if len(sizes) < 2:
        return []
    reference = reference if reference in sizes else max(sizes, key=sizes.get)
    rows = [compare(run, a, reference) for a in sizes if a != reference]
    return [r for r in rows if r and r["tasks"] >= MIN_TASKS]
