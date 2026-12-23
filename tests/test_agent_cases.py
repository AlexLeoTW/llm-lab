"""Check the generated answers with separate solvers, not with the generators' own code."""

from hashlib import sha256
import json
import re
import shutil
import subprocess

import pytest

from lab import cases
from lab.grading import grade
from lab.workspace import Workspace


def build(**params):
    return cases.SETS["agent-tasks"](131072, 16384, 1, params)


def pick(name, **params):
    return [c for c in build(**params) if c.id.startswith(name)]


def attempt(case, edits, answer="DONE"):
    """Grade a scripted run: edits is [(path, old, new)]."""
    calls = [{"function": {"name": "edit_file", "arguments": {"path": p, "old_text": o, "new_text": n}}} for p, o, n in edits]
    message = lambda content, tools=(): {"message": {"content": content, "tool_calls": list(tools)}}  # noqa: E731
    trial = {"kind": "agent", "expected": case.expected, "answer_format": "json", "workspace": case.workspace}
    return grade(trial, {"turns": [{"response": message("", calls)}], "response": message(answer)})


def test_defaults_and_growth():
    small, large = build(), {c.id: c for c in build(count=4)}
    assert len({c.id for c in small}) == 18 and all(large[c.id] == c for c in small)
    with pytest.raises(ValueError, match="agent-tasks"):
        build(levels=[4])


def test_tasks_are_pinned():
    # See test_hard_cases: archived runs only compare while tasks stay the same.
    text = json.dumps([[c.id, c.prompt, c.expected, c.workspace, c.max_turns, c.tools] for c in build()])
    assert sha256(text.encode()).hexdigest() == "c5dd8bcd6e1754a4e98faf8abb189f51e0671d71a3ab11c4f1ac7256d7885719"


@pytest.mark.parametrize("case", pick("rename") + pick("config"), ids=lambda c: c.id)
def test_right_edits_pass_and_partial_ones_fail(case):
    files, wanted = case.workspace["files"], case.expected["files"]
    edits = [(path, files[path], text) for path, text in wanted.items()]
    assert all(old != new for _, old, new in edits)
    assert attempt(case, edits) == "passed"
    assert attempt(case, edits[:-1]) == attempt(case, []) == "incorrect"


def test_blind_rename_fails():
    for case in pick("rename"):
        old, new = re.search(r"function (\w+) that .* exports to (\w+)\.", case.prompt).groups()
        edits = [(p, t, t.replace(old, new)) for p, t in case.workspace["files"].items() if old in t]
        assert attempt(case, edits) == "incorrect"


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_renamed_projects_still_link(tmp_path):
    for case in pick("rename", count=1):
        for state, files in (("before", case.workspace["files"]), ("after", {**case.workspace["files"], **case.expected["files"]})):
            root = tmp_path / case.id / state
            for path, text in files.items():
                text = re.sub(r"from '(\.[^']*)'", lambda m: f"from '{m[1]}{'/index' if m[1].endswith('/api') else ''}.ts'", text)
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(text)
            names = [p for p in files if p.startswith("src/features/")]
            (root / "main.mjs").write_text("".join(f"import * as m{i} from './{p}';\n" for i, p in enumerate(names))
                + "".join(f"for (const v of Object.values(m{i})) if (v?.constructor === Object && !(v.remote && v.local)) throw v;\n"
                          for i in range(len(names))))
            (root / "package.json").write_text('{"type": "module"}')
            done = subprocess.run(["node", "--experimental-strip-types", root / "main.mjs"], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr


def broken_rules(files):
    """Check docs/rules.md file by file, using only the values written in the files."""
    services = {json.loads(t)["name"]: json.loads(t) for p, t in files.items() if p.startswith("services/")}
    broken = []
    for name, s in services.items():
        needs = [services[d] for d in s["depends_on"]]
        rules = [s["replicas"] == {"critical": 3, "normal": 2, "batch": 1}[s["tier"]],
                 s["timeout_s"] == s["work_s"] + max([d["timeout_s"] for d in needs] or [0]),
                 s["memory_mb"] == 128 * s["replicas"] + 64 * len(needs),
                 s["alert_s"] == s["timeout_s"] * (2 if s["tier"] == "critical" else 3),
                 s["tier"] != "critical" or all(d["tier"] != "batch" for d in needs)]
        broken += [(name, i + 1) for i, ok in enumerate(rules) if not ok]
    return broken


def test_config_answers_follow_the_rules():
    for case in pick("config", count=5):
        before = case.workspace["files"]
        after = {**before, **case.expected["files"]}
        slow, work, important = re.search(r"work_s of the (\w+) service to (\d+) and the tier of the (\w+) service", case.prompt).groups()
        assert broken_rules(before) == broken_rules(after) == []
        assert json.loads(after[f"services/{slow}.json"])["work_s"] == int(work)
        assert json.loads(after[f"services/{important}.json"])["tier"] == "critical"
        by_hand = 0
        for path in case.expected["files"]:
            old, new = json.loads(before[path]), json.loads(after[path])
            assert old["depends_on"] == new["depends_on"]
            by_hand += (old["work_s"] != new["work_s"]) + (old["tier"] != new["tier"])
        assert by_hand >= 3  # the two requested changes and at least one forced by rule 5


def test_incident_answers_can_be_found_with_the_tools():
    for case in pick("incident", count=5):
        w = Workspace(case.workspace["files"])
        request, service = re.search(r"Request (\w+) to the (\w+) service", case.prompt).groups()
        while True:
            lines = w.call({"name": "search", "arguments": {"text": f"req={request}"}}).splitlines()
            own = [x.split(": ", 1)[1] for x in lines if x.startswith(f"logs/{service}.log")]
            tries = {int(m[1]): (m[2], m[3]) for x in own if (m := re.search(rf"req={request} attempt=(\d) call (\w+) req=(\w+)", x))}
            failed = next(x for x in own if f"req={request} failed" in x)
            if not tries:
                break
            assert failed.endswith("E_UPSTREAM")
            service, request = tries[max(tries)]
        when, code = failed.split()[0], failed.split("code=")[1]
        live = [x.split()[-1] for x in case.workspace["files"][f"deploys/{service}.txt"].splitlines() if x.split()[0] <= when]
        answer = {"service": service, "code": code, "version": live[-1]}
        assert answer == case.expected["answer"] and attempt(case, [], json.dumps(answer)) == "passed"
