"""Score archived Ollama responses without sending another request."""

import json
import re


VERSION = 2


def same_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_value(a, b) for a, b in zip(actual, expected)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_value(actual[key], expected[key]) for key in expected
        )
    return actual == expected


def final_json(content):
    content = content.strip()
    try:
        return json.loads(content)
    except ValueError:
        pass
    # Some templates put reasoning in the answer field, with or without an
    # opening marker. Only accept JSON after an explicit reasoning boundary.
    block = re.match(r"<(think|analysis)>.*?</\1>\s*", content, re.DOTALL)
    if block:
        content = content[block.end():]
    else:
        boundary = re.search(r"^\s*</(?:think|analysis)>\s*", content, re.MULTILINE)
        if boundary:
            content = content[boundary.end():]
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n```", content, re.IGNORECASE | re.DOTALL)
    return json.loads(fenced.group(1) if fenced else content)


def structured_calls(message):
    calls = []
    for tool_call in message.get("tool_calls") or []:
        function = tool_call["function"]
        arguments = function["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            raise ValueError("Expected a tool argument object")
        calls.append({"name": function["name"], "arguments": arguments})
    return calls


def grade(trial, record):
    if "error" in record:
        return "request_error"
    response = record["response"]
    if response.get("done_reason") == "length":
        return "truncated"
    expected = trial["expected"]
    try:
        if trial["kind"] == "tool":
            actual = structured_calls(response["message"])
        else:
            content = response.get("response", response.get("message", {}).get("content", ""))
            actual = final_json(content)
            if trial.get("answer_format") != "json":
                actual = actual["answer"]
    except (AttributeError, KeyError, TypeError, ValueError):
        return "malformed"
    return "passed" if same_value(actual, expected) else "incorrect"
