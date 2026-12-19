"""Expand a suite into the exact requests the runner sends."""

from __future__ import annotations

from . import cases
from .model import Family, Suite


def build(family: Family, suite: Suite) -> list[dict]:
    trials = []
    for block in suite.blocks:
        for context in block.contexts:
            options = {**family.sampling, **block.options, "num_ctx": context, "num_predict": block.output}
            for repeat in range(1, block.repeats + 1):
                for set_name in block.cases:
                    for case in cases.SETS[set_name](context, block.output, repeat, block.params):
                        trials.append(_trial(case, set_name, context, repeat, options))
    ids = [trial["id"] for trial in trials]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"suite {suite.name!r} repeats trial ids: {', '.join(duplicates)}")
    return trials


def _trial(case: cases.Case, set_name: str, context: int, repeat: int, options: dict) -> dict:
    if case.endpoint == "generate":
        payload = {"prompt": case.prompt, "options": options}
    else:
        payload = {"messages": [{"role": "user", "content": case.prompt}], "options": options}
        if case.tools:
            payload["tools"] = list(case.tools)
    trial = {
        "id": f"{case.id}-{context}-r{repeat}",
        "case": case.id,
        "set": set_name,
        "kind": case.kind,
        "context": context,
        "repeat": repeat,
        "endpoint": case.endpoint,
        "payload": payload,
    }
    if case.kind != "throughput":
        trial["expected"] = case.expected
        trial["answer_format"] = case.answer_format
    return trial
