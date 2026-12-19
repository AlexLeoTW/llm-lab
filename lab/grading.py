"""Score saved Ollama responses offline. Bump VERSION when outcomes can change."""

from __future__ import annotations

import json
import re

# v2: legacy benchmarks/grading.py. v3: same rules, answer_format "answer-key".
VERSION = 3
OUTCOMES = ("passed", "incorrect", "malformed", "truncated", "request_error")


def same_value(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(same_value(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(same_value(actual[k], expected[k]) for k in expected)
    return actual == expected


def final_json(content: str):
    content = content.strip()
    try:
        return json.loads(content)
    except ValueError:
        pass
    # Some templates leave reasoning in the answer. Only accept JSON after an
    # explicit reasoning boundary, with or without the opening marker.
    block = re.match(r"<(think|analysis)>.*?</\1>\s*", content, re.DOTALL)
    if block:
        content = content[block.end():]
    else:
        boundary = re.search(r"^\s*</(?:think|analysis)>\s*", content, re.MULTILINE)
        if boundary:
            content = content[boundary.end():]
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n```", content, re.IGNORECASE | re.DOTALL)
    return json.loads(fenced.group(1) if fenced else content)


def structured_calls(message: dict) -> list[dict]:
    calls = []
    for tool_call in message.get("tool_calls") or []:
        function = tool_call["function"]
        arguments = function["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            raise ValueError("expected a tool argument object")
        calls.append({"name": function["name"], "arguments": arguments})
    return calls


def grade(trial: dict, record: dict) -> str | None:
    """Return an outcome from OUTCOMES, or None for ungraded throughput trials."""
    if trial["kind"] == "throughput":
        return None
    if "legacy_outcome" in record:
        return record["legacy_outcome"]  # graded by the benchmark that produced the archive
    if "error" in record or "response" not in record:
        return "request_error"
    response = record["response"]
    if response.get("done_reason") == "length":
        return "truncated"
    try:
        if trial["kind"] == "tool":
            actual = structured_calls(response["message"])
        else:
            content = response.get("response", response.get("message", {}).get("content", ""))
            actual = final_json(content)
            # Legacy Flint trials carry no answer_format and use the answer key.
            if trial.get("answer_format") != "json":
                actual = actual["answer"]
    except (AttributeError, KeyError, TypeError, ValueError):
        return "malformed"
    return "passed" if same_value(actual, trial["expected"]) else "incorrect"
