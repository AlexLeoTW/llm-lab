import pytest

from lab import facts, runner, workspace
from lab.grading import grade

FILES = {"src/a.ts": "one();\ntwo();\ntwo();\n", "conf/x.json": '{"a": 1}', "README.md": "hello\n"}


def call(name, **arguments):
    return {"function": {"name": name, "arguments": arguments}}


def reply(content="", *tool_calls, **extra):
    return {"done": True, "message": {"role": "assistant", "content": content, "tool_calls": list(tool_calls)},
            "eval_count": 10, "eval_duration": 10**9, "prompt_eval_count": 100, "prompt_eval_duration": 10**9, **extra}


def trial(expected, max_turns=5, flaky=()):
    return {"id": "t", "kind": "agent", "endpoint": "chat", "expected": expected, "answer_format": "json",
            "workspace": {"files": FILES, "flaky": list(flaky)}, "max_turns": max_turns,
            "payload": {"messages": [{"role": "user", "content": "go"}], "options": {}, "tools": []}}


class Scripted:
    """Stands in for Ollama and records what the model would have seen."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def infer(self, endpoint, tag, payload, think=None):
        self.seen.append(list(payload["messages"]))
        return self.replies.pop(0)

    def running(self):
        return []


def play(t, *replies):
    api, record = Scripted(*replies), {"digest": "d"}
    runner.run_trial(api, "m", t, None, record)
    return api, record


def test_tools():
    w = workspace.Workspace(FILES, flaky=["README.md"])
    assert w.call(call("list_files", folder="src/")["function"]) == "src/a.ts"
    assert w.call(call("read_file", path="src/a.ts", start=2, end=9)["function"]) == \
        "[src/a.ts, lines 2 to 3 of 3]\ntwo();\ntwo();"
    assert w.call(call("search", text="two")["function"]) == "src/a.ts:2: two();\nsrc/a.ts:3: two();"
    assert "temporarily locked" in w.call(call("read_file", path="README.md")["function"])
    assert "hello" in w.call(call("read_file", path="README.md")["function"])


@pytest.mark.parametrize("bad, message", [
    (call("edit_file", path="src/a.ts", old_text="two();", new_text="x"), "occurs 2 times"),
    (call("edit_file", path="nope", old_text="a", new_text="b"), "no such file"),
    (call("edit_file", path="src/a.ts"), "missing"),
    (call("read_file", path="src/a.ts", start="x"), "invalid literal"),
    (call("read_file", path=["src/a.ts"]), "unhashable"),
    (call("rm", path="/"), "unknown tool"),
    ({"function": {"name": "search", "arguments": "{"}}, "Error"),
    ({"function": {}}, "unknown tool"),
])
def test_bad_calls_become_error_text(bad, message):
    w = workspace.Workspace(FILES)
    result = w.call(bad["function"])
    assert result.startswith("Error: ") and message in result and w.files == FILES


def test_loop_feeds_results_back_and_grades_by_replay():
    t = trial({"files": {"src/a.ts": "three();\ntwo();\ntwo();\n"}, "answer": 1})
    edit = call("edit_file", path="src/a.ts", old_text="one", new_text="three")
    api, record = play(t, reply("", call("read_file", path="src/a.ts"), edit), reply("1"))
    assert [m["role"] for m in api.seen[1]] == ["user", "assistant", "tool", "tool"]
    assert api.seen[1][-1] == {"role": "tool", "tool_name": "edit_file", "content": "Edited src/a.ts."}
    assert len(record["turns"]) == 1 and grade(t, record) == "passed"
    assert grade(t, {**record, "response": reply("2")}) == "incorrect"
    assert grade(t, {**record, "response": reply('"1"')}) == "misformatted"
    assert facts.totals(record)["eval_count"] == 20


def test_wrong_or_unrelated_edits_fail():
    edit = call("edit_file", path="README.md", old_text="hello", new_text="bye")
    t = trial({"answer": 1})
    assert grade(t, play(t, reply("", edit), reply("1"))[1]) == "incorrect"
    assert grade(t, play(t, reply("1"))[1]) == "passed"


def test_json_files_compare_by_value():
    t = trial({"files": {"conf/x.json": '{\n  "a": 2\n}'}})
    good = call("edit_file", path="conf/x.json", old_text="1", new_text=" 2 ")
    broken = call("edit_file", path="conf/x.json", old_text="1", new_text="2,,")
    assert grade(t, play(t, reply("", good), reply("done"))[1]) == "passed"
    assert grade(t, play(t, reply("", broken), reply("done"))[1]) == "incorrect"


def test_running_out_of_turns_or_tokens_is_truncated():
    look = reply("", call("list_files", folder=""))
    t = trial({"answer": 1}, max_turns=2)
    api, record = play(t, look, look, reply("1"))
    assert len(api.seen) == 2 and grade(t, record) == "truncated"
    assert grade(t, play(t, reply("", done_reason="length"))[1]) == "truncated"
