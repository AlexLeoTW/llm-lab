"""Time the short jobs of OMP's `tiny` model, titles and captions, and count replies nobody would see."""

from __future__ import annotations

from math import ceil
from statistics import median

from . import grading, short

KINDS = ("title", "caption")


def rows(run, alias: str) -> list[dict]:
    """One row per job in the run."""
    groups = [(kind, [t for t in run.trials if t["kind"] == kind]) for kind in KINDS]
    first = run.trials[0]["kind"] if run.trials else None  # the job whose first request loaded the model
    return [{"run_id": run.run_id, "alias": alias, "kind": kind,
             **score(run.models[alias], trials, cold=kind == first)} for kind, trials in groups if trials]


def score(model, trials: list[dict], cold: bool = True) -> dict:
    limit = trials[0].get("limit_s")
    passed = off = leaks = in_time = 0
    walls = []
    for trial in trials:
        record = model.records.get(trial["id"]) or {}
        if "error" in record or "response" not in record:
            continue
        passed += grading.grade(trial, record) == "passed"
        off += short.off_length(trial, record["response"])
        leaks += short.leaked(record["response"])
        if (wall := record.get("wall_seconds")) is not None:
            walls.append(wall)
            in_time += limit is None or wall <= limit
    walls.sort()
    first = (model.metadata.get("first_request") or {}).get("wall_seconds") if cold else None
    return {"planned": len(trials), "passed": passed, "off_length": off, "leaked": leaks,
            "first_request_s": None if first is None else round(first, 2),
            "median_s": round(median(walls), 2) if walls else None,
            "p95_s": round(walls[ceil(0.95 * len(walls)) - 1], 2) if walls else None,
            "max_s": round(walls[-1], 2) if walls else None,
            "limit_s": limit, "late": None if limit is None else len(trials) - in_time}


def latest(rows: list[dict], order: list[str]) -> list[dict]:
    """Each candidate's row per job, from its latest run."""
    keep = {}
    for row in sorted(rows, key=lambda r: order.index(r["run_id"])):
        keep[row["kind"], row["alias"]] = row
    return sorted(keep.values(), key=lambda r: KINDS.index(r["kind"]))
