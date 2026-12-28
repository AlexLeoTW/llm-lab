"""Score saved Ollama responses offline. Bump VERSION when outcomes can change."""

from __future__ import annotations

import json
import re

from . import short, translation, workspace
from .cases import tiny

# v2: legacy benchmarks/grading.py. v3: same rules, answer_format "answer-key".
# v4: a right value in the wrong format is "misformatted", not incorrect or malformed.
VERSION = 4
OUTCOMES = ("passed", "misformatted", "incorrect", "malformed", "truncated", "request_error")


def same_value(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(same_value(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(same_value(actual[k], expected[k]) for k in expected)
    return actual == expected


def after_reasoning(content: str) -> str:
    # Some templates leave reasoning in the answer. Only accept JSON after an
    # explicit reasoning boundary, with or without the opening marker.
    block = re.match(r"<(think|analysis)>.*?</\1>\s*", content, re.DOTALL)
    if block:
        content = content[block.end():]
    else:
        boundary = re.search(r"^\s*</(?:think|analysis)>\s*", content, re.MULTILINE)
        if boundary:
            content = content[boundary.end():]
    return content


def final_json(content: str):
    content = content.strip()
    try:
        return json.loads(content)
    except ValueError:
        pass
    content = after_reasoning(content)
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n```", content, re.IGNORECASE | re.DOTALL)
    return json.loads(fenced.group(1) if fenced else content)


def last_value(content: str):
    """The last complete JSON value in the answer, whatever surrounds it.

    Unwraps {"answer": value} and JSON inside a string. Raises ValueError if there is none.
    """
    text = after_reasoning(content.strip())
    decoder = json.JSONDecoder()
    found, position = [], 0
    while match := re.compile(r'(?<![\w.])(?:[\[{"]|-?\d|true\b|false\b|null\b)').search(text, position):
        try:
            value, position = decoder.raw_decode(text, match.start())
            found.append(value)
        except ValueError:
            position = match.start() + 1
    if not found:
        raise ValueError("no JSON value")
    value = found[-1]
    if isinstance(value, dict) and value.keys() == {"answer"}:
        value = value["answer"]
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    return value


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
    if trial["kind"] == "decision":
        level = chosen_level(trial, response)
        return "malformed" if level is None else "passed" if level in trial["accept"] else "incorrect"
    if trial["kind"] in ("title", "caption"):
        return short.grade({**trial, "expected": tiny.labels(trial)}, response)
    if trial["kind"] == "translation":
        return translation.grade(trial, response)
    if response.get("done_reason") == "length":
        return "truncated"
    if trial["kind"] == "agent":
        return grade_agent(trial, record)
    if trial["kind"] == "tool":
        try:
            actual = structured_calls(response["message"])
        except (AttributeError, KeyError, TypeError, ValueError):
            return "malformed"
        return "passed" if same_value(actual, trial["expected"]) else "incorrect"
    content = response.get("response", response.get("message", {}).get("content", ""))
    return grade_answer(trial, content)


def chosen_level(trial: dict, response: dict) -> str | None:
    """The level a judge chose. Like OMP, take the first level named anywhere in a chat reply."""
    try:
        if "answers" in response:
            level = response["answers"]["level"]["choice"]
            return level if level in trial["levels"] else None
        named = re.search(rf"(?<!\w)(?:{'|'.join(trial['levels'])})(?!\w)", response["message"]["content"], re.IGNORECASE)
    except (KeyError, TypeError):
        return None
    return named[0].lower() if named else None


def grade_agent(trial: dict, record: dict) -> str:
    """Replay the edits, then compare every file and the final answer."""
    if workspace.calls(record["response"]):
        return "truncated"  # still working when the turns ran out
    expected = trial["expected"]
    wanted = {**trial["workspace"]["files"], **expected.get("files", {})}
    files = workspace.replay(trial, record)
    if not all(workspace.same_file(files[path], text, path) for path, text in wanted.items()):
        return "incorrect"
    if "answer" not in expected:
        return "passed"
    return grade_answer({**trial, "expected": expected["answer"]}, record["response"]["message"].get("content", ""))


def grade_answer(trial: dict, content: str) -> str:
    outcome = grade_text(trial, content)
    if outcome != "passed":
        try:
            if same_value(last_value(content), trial["expected"]):
                return "misformatted"
        except (AttributeError, TypeError, ValueError):
            pass
    return outcome


def grade_text(trial: dict, content: str) -> str:
    try:
        actual = final_json(content)
        # Legacy Flint trials carry no answer_format and use the answer key.
        if trial.get("answer_format") != "json":
            actual = actual["answer"]
    except (AttributeError, KeyError, TypeError, ValueError):
        return "malformed"
    return "passed" if same_value(actual, trial["expected"]) else "incorrect"
