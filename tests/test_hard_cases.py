from hashlib import sha256
import json
import shutil
import subprocess

import pytest

from lab import cases
from lab.cases import hard


def build(**params):
    return cases.SETS["coding-hard"](32768, 8192, 1, params)


def test_default_is_thirty_distinct_json_tasks():
    built = build()
    assert len({c.id for c in built}) == len({c.prompt for c in built}) == 30
    assert all(c.expected and json.loads(json.dumps(c.expected)) == c.expected for c in built)


def test_tasks_are_pinned():
    # A changed digest means archived coding-hard runs no longer compare with new
    # ones: revert, or give the changed tasks a new template or set name.
    text = json.dumps([[c.id, c.prompt, c.expected] for c in build()])
    assert sha256(text.encode()).hexdigest() == "fef3f0fd117b3bcc6fe6f9bd7ff5b6441bc6f490a9edbddecb72f51dac98ed53"


def test_long_tasks_are_pinned():
    text = json.dumps([[c.id, c.prompt, c.expected] for c in build(levels=[4, 5, 6])])
    assert sha256(text.encode()).hexdigest() == "096cf2356a8f2946bf4445df7b7188c4258c994af31423e9c1974b2ce0d3060b"


def test_growing_or_filtering_keeps_existing_tasks():
    small = {c.id: c for c in build()}
    large = {c.id: c for c in build(count=10)}
    assert len(large) == 150
    assert all(large[i] == c for i, c in small.items())
    assert {c.id: c for c in build(levels=[3])} == {i: c for i, c in small.items() if "-l3-" in i}
    assert build(seed=2)[0].prompt != build()[0].prompt


@pytest.mark.parametrize("params", [{"count": 0}, {"levels": []}, {"levels": [7]}])
def test_bad_params_are_rejected(params):
    with pytest.raises(ValueError, match="coding-hard"):
        build(**params)


def test_edits_use_current_line_numbers():
    steps = [("move", 1, 3), ("delete", 1, 2), ("insert", 1, "x"), ("swap", 1, 3)]
    # abcd -> bcad -> ad -> axd -> dxa
    assert hard.apply_edits(list("abcd"), steps) == ["d", "x", "a"]


def test_schedule_by_hand():
    tasks = {"A": (3, 1, []), "B": (2, 9, []), "C": (4, 5, []), "D": (1, 8, ["B"]), "E": (2, 2, ["C", "D"])}
    # 0: B, C. 2: B ends, D starts. 3: D ends, A starts. 4: C ends, E starts. 6: both end.
    assert hard.run_schedule(tasks, 2) == {"A": 6, "B": 2, "C": 4, "D": 3, "E": 6}


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_imports_match_node(tmp_path):
    for case in build(count=3, levels=[1, 2, 3, 4, 5, 6]):
        if not case.id.startswith("imports"):
            continue
        folder = tmp_path / case.id
        folder.mkdir()
        for part in case.prompt.split("// ")[1:]:
            name, source = part.split("\n", 1)
            source = source.split("\nReturn only")[0].replace("';", ".mjs';")
            (folder / name.replace(".ts", ".mjs")).write_text(source)
        out = subprocess.run(["node", folder / "main.mjs"], capture_output=True, text=True, check=True).stdout
        assert json.loads(out) == case.expected
