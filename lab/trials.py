"""Expand a suite into the exact requests the runner sends."""

from __future__ import annotations

from base64 import b64encode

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
    if case.images and case.endpoint != "chat":
        raise ValueError(f"case {case.id!r}: images need the chat endpoint")
    if case.endpoint == "decision":
        payload = {**case.meta["request"], "options": options}
    elif case.endpoint == "generate":
        payload = {"prompt": case.prompt, "options": options}
    else:
        message = {"role": "user", "content": case.prompt}
        if case.images:
            # Base64 in the payload, so trials.jsonl archives the exact image sent.
            message["images"] = [b64encode(image).decode("ascii") for image in case.images]
        messages = [message]
        if case.system is not None:
            messages.insert(0, {"role": "system", "content": case.system})
        if case.opening is not None:
            messages.append({"role": "assistant", "content": case.opening})
        payload = {"messages": messages, "options": options}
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
    if case.kind == "decision":
        # The same prompt on several ladders is one task, so they share a case name.
        trial |= {key: case.meta[key] for key in ("case", "ladder", "levels", "accept", "limit_s")}
    elif "limit_s" in case.meta:
        trial["limit_s"] = case.meta["limit_s"]
    return trial
