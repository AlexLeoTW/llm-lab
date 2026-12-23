import pytest

from lab.grading import grade

CODING = {"kind": "coding", "expected": [1, 2], "answer_format": "json"}
LEGACY = {"kind": "coding", "expected": [1, 2]}  # Flint v2 trials: {"answer": ...}
TOOL = {"kind": "tool", "expected": [{"name": "read", "arguments": {"path": "a"}}]}


def chat(content="", **message):
    return {"response": {"done": True, "message": {"content": content, **message}}}


@pytest.mark.parametrize("content, outcome", [
    ("[1, 2]", "passed"),
    ("<think>hmm</think>\n[1, 2]", "passed"),
    ("reasoning\n</think>\n[1, 2]", "passed"),
    ("```json\n[1, 2]\n```", "passed"),
    ("[1, 3]", "incorrect"),
    # Right value, wrong format: a failure, but not a wrong answer.
    ('"[1, 2]"', "misformatted"),
    ("The answer is [1, 2]", "misformatted"),
    ('{"answer": [1, 2]}', "misformatted"),
    ("[1, 2]]", "misformatted"),
    # Only the last value counts, and never one from the reasoning.
    ("It could be [1, 2], but it is [1, 3]", "malformed"),
    ("<think>[1, 2]</think>\nNot sure", "malformed"),
    ("[1, 2", "malformed"),
    ("", "malformed"),
])
def test_json_answers(content, outcome):
    assert grade(CODING, chat(content)) == outcome


def test_legacy_answer_key():
    record = {"response": {"done": True, "response": '{"answer": [1, 2]}'}}
    assert grade(LEGACY, record) == "passed"
    assert grade({**LEGACY, "answer_format": "answer-key"}, record) == "passed"


def test_tool_calls():
    call = {"function": {"name": "read", "arguments": {"path": "a"}}}
    assert grade(TOOL, chat(tool_calls=[call])) == "passed"
    string_args = {"function": {"name": "read", "arguments": '{"path": "a"}'}}
    assert grade(TOOL, chat(tool_calls=[string_args])) == "passed"
    assert grade(TOOL, chat("I will read it")) == "incorrect"


def test_misformatted_scalars_and_answer_key():
    number = {"kind": "coding", "expected": 2, "answer_format": "json"}
    assert grade(number, chat('"2"')) == "misformatted"
    assert grade(number, chat("The count is 2.")) == "misformatted"
    assert grade(number, chat("useState2")) == "malformed"
    quoted = {"response": {"done": True, "response": '{"answer": "[1, 2]"}'}}
    assert grade(LEGACY, quoted) == "misformatted"
    assert grade(LEGACY, {"response": {"done": True, "response": "[1, 2]"}}) == "misformatted"


def test_errors_and_truncation():
    assert grade(CODING, {"error": "boom"}) == "request_error"
    assert grade(CODING, {"response": {"done_reason": "length", "message": {"content": ""}}}) == "truncated"
    assert grade({"kind": "throughput"}, {}) is None
