"""Score a judge's reasoning-level choices: which way it errs, how fast it answers."""

from __future__ import annotations

from math import ceil
from statistics import median

from . import grading
from .cases.judge import LEVELS

GIB = 1024**3
ALL = "every set"


def rows(run, alias: str) -> list[dict]:
    """One row per ladder, then one over all of them."""
    trials = [t for t in run.trials if t["kind"] == "decision"]
    ladders = list(dict.fromkeys(t["ladder"] for t in trials))
    groups = [(name, [t for t in trials if t["ladder"] == name]) for name in ladders]
    if len(groups) > 1:
        groups.append((ALL, trials))
    return [{"run_id": run.run_id, "alias": alias, "ladder": name, **score(run.models[alias], group)}
            for name, group in groups] if trials else []


def score(model, trials: list[dict]) -> dict:
    outcome = {"right": 0, "too_low": 0, "too_high": 0, "off_by_two": 0, "no_answer": 0}
    hardest = [0, 0]
    walls, sizes = [], []
    in_time = right_in_time = 0
    for trial in trials:
        record = model.records.get(trial["id"]) or {}
        level = choice(trial, record)
        step = 0 if level is None else error(level, trial["accept"])
        right = level is not None and step == 0
        outcome["right"] += right
        outcome["no_answer"] += level is None
        outcome["too_low"] += step < 0
        outcome["too_high"] += step > 0
        outcome["off_by_two"] += abs(step) >= 2
        if trial["expected"] == LEVELS[-1]:
            hardest[0] += right
            hardest[1] += 1
        wall = record.get("wall_seconds")
        if level is not None and wall is not None:
            walls.append(wall)
            in_time += wall <= trial["limit_s"]
            right_in_time += right and wall <= trial["limit_s"]
        if (size := (record.get("running_model") or {}).get("size_vram")):
            sizes.append(size)
    walls.sort()
    first = (model.metadata.get("first_request") or {}).get("wall_seconds")
    return {"planned": len(trials), **outcome, "hardest_right": hardest[0], "hardest_planned": hardest[1],
            "median_s": round(median(walls), 2) if walls else None,
            "p95_s": round(walls[ceil(0.95 * len(walls)) - 1], 2) if walls else None,
            "max_s": round(walls[-1], 2) if walls else None,
            "limit_s": trials[0]["limit_s"], "in_time": in_time, "right_in_time": right_in_time,
            "first_request_s": None if first is None else round(first, 2),
            "vram_gib": round(median(sizes) / GIB, 2) if sizes else None}


def choice(trial: dict, record: dict) -> str | None:
    if "error" in record or "response" not in record:
        return None
    return grading.chosen_level(trial, record["response"])


def error(level: str, accept: list[str]) -> int:
    """Levels away from the nearest right answer: negative is too little thinking."""
    at, right = LEVELS.index(level), [LEVELS.index(a) for a in accept]
    return min((at - r for r in right), key=abs)


def misses(run, order: list[str]) -> list[dict]:
    """Every trial that at least one candidate got wrong, with each candidate's answer."""
    found = []
    for trial in (t for t in run.trials if t["kind"] == "decision"):
        answers = {a: choice(trial, run.models[a].records.get(trial["id"]) or {}) for a in order if a in run.models}
        if any(answer not in trial["accept"] for answer in answers.values()):
            found.append({"run_id": run.run_id, "case": trial["case"], "ladder": trial["ladder"],
                          "accept": trial["accept"], "answers": answers})
    return found
