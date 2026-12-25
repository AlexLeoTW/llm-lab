import json
import re

import pytest

from lab import cli, decisions, facts, grading, model, preflight, report, runner, runs, trials
from lab.cases import judge
from lab.paths import ROOT

D1, TEV, E4B, E2B = "d1:3b-q8_0", "tev1:0.8b", "gemma4:e4b-it-q4_K_M", "gemma4:e2b-it-q8_0"
EXPECTED = {p["prompt"]: p["level"] for p in judge.prompts()}


def built():
    family = model.load_any("omp-judge")
    return trials.build(family, family.suite("judge"))


def native(level):
    return {"answers": {"level": {"type": "choice", "choice": level, "probabilities": {}, "confidence": 1}}}


def chat(text, **extra):
    return {"message": {"content": text}, "done": True, **extra}


# --- cases -------------------------------------------------------------------

def test_chat_prompt_is_the_one_omp_renders():
    golden = json.loads((ROOT / "tests/data/omp-judge-prompts.json").read_text())
    assert {",".join(ladder) for ladder in judge.LADDERS.values()} == set(golden["prompts"])
    for ladder, wanted in golden["prompts"].items():
        system, user = judge.messages(golden["request"], ladder.split(","))
        assert (system["content"], user["content"]) == (wanted["system"], wanted["user"])


def test_prompts_are_valid():
    items = judge.prompts()
    assert len(items) == 60 == len({p["id"] for p in items}) == len(EXPECTED)
    for p in items:
        assert p.keys() <= {"id", "level", "also", "why", "prompt"} and p["why"]
        if "also" in p:
            assert abs(judge.LEVELS.index(p["also"]) - judge.LEVELS.index(p["level"])) == 1


def test_prompts_are_already_as_omp_cleans_them():
    # OMP drops fenced code and paired tags, shortens hashes, squeezes blanks, and cuts at 2,000 characters.
    for text in EXPECTED:
        assert len(text) <= 2000 and "```" not in text
        assert not re.search(r"[ \t]{2,}|\n{3,}|\b[0-9a-fA-F]{12,}\b|<([a-zA-Z][\w-]*)(?:\s[^>]*)?>[\s\S]*?</\1>", text)


@pytest.mark.parametrize("level, also, ladder, right", [
    ("medium", None, "all", ["medium"]),
    ("medium", "low", "all", ["low", "medium"]),
    ("high", None, "no-high", ["medium", "xhigh"]),
    ("medium", "low", "no-medium", ["low", "high"]),
    ("high", "xhigh", "no-medium", ["high", "xhigh"]),
    ("xhigh", "high", "no-high", ["xhigh"]),
])
def test_accepted_levels(level, also, ladder, right):
    assert judge.accepted(level, also, judge.LADDERS[ladder]) == right


def test_trials_offer_only_the_ladder():
    items = built()
    assert len(items) == 180
    for t in items:
        assert list(t["payload"]["questions"]["level"]["criteria"]) == t["levels"]
        assert t["accept"] and set(t["accept"]) <= set(t["levels"])


# --- grading -----------------------------------------------------------------

TRIAL = {"kind": "decision", "levels": list(judge.LEVELS), "accept": ["xhigh"], "expected": "xhigh"}


@pytest.mark.parametrize("response, outcome", [
    (native("xhigh"), "passed"),
    (native("high"), "incorrect"),
    ({"answers": {}}, "malformed"),
    (chat("xhigh"), "passed"),
    (chat("**XHigh** because the cause is open; not low."), "passed"),
    (chat('{"effort": "high"} or xhigh'), "incorrect"),
    (chat("xhigh", done_reason="length"), "passed"),  # OMP reads what arrived
    (chat("This is very highly uncertain."), "malformed"),
    (chat(""), "malformed"),
])
def test_grade(response, outcome):
    assert grading.grade(TRIAL, {"response": response}) == outcome


def test_a_level_that_was_not_offered_is_no_answer():
    trial = {**TRIAL, "levels": ["low", "medium", "xhigh"]}
    assert grading.grade(trial, {"response": native("high")}) == "malformed"


def test_error_is_the_distance_to_the_nearest_right_answer():
    assert decisions.error("low", ["medium", "xhigh"]) == -1
    assert decisions.error("low", ["xhigh"]) == -3
    assert decisions.error("xhigh", ["low", "medium"]) == 2
    assert decisions.error("medium", ["medium"]) == 0


# --- preflight, run, and report --------------------------------------------------

def request_of(payload):
    if "state" in payload:
        return payload["state"]["request"]
    text = payload["messages"][1]["content"]
    return re.search(r"<request>(.*)</request>", text, re.DOTALL)[1].replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def reply(endpoint, payload):
    """D1 is always right, Tev always says xhigh, E4B always low in prose, E2B never names a level."""
    if endpoint == "generate":
        return None
    level = EXPECTED.get(request_of(payload), "low")
    if payload["model"] == D1:
        offered = list(payload["questions"]["level"]["criteria"])
        return native(level if level in offered else judge.accepted(level, None, offered)[0])
    if payload["model"] == TEV:
        return native("xhigh")
    text = "The level is `low`." if payload["model"] == E4B else "I cannot say."
    return {"message": {"role": "assistant", "content": text}}


@pytest.fixture
def judges(fake_ollama, monkeypatch, tmp_path):
    for tag in (D1, TEV):
        fake_ollama.add(tag, capabilities=("decision",))
    for tag in (E4B, E2B):
        fake_ollama.add(tag)
    fake_ollama.reply = reply
    monkeypatch.setattr(preflight, "RUNS", tmp_path)
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    return fake_ollama


def test_preflight_uses_each_models_own_route(judges, capsys):
    code = cli.main(["preflight", "omp-judge", "judge", "--allow-dirty", "--json"])
    results = {(r["group"], r["target"]): r for r in json.loads(capsys.readouterr().out)["results"]}
    assert code == 0, results
    assert "/v1/systemone" in results[("smoke", "d1-3b")]["detail"]
    assert "low through /api/chat" in results[("smoke", "gemma-e4b")]["detail"]
    assert results[("smoke", "gemma-e2b")]["status"] == "warn"  # a bad answer is a result, not a broken setup
    assert results[("load", "d1-3b")]["status"] == "pass"  # its 4096 context is the server's choice
    assert judges.loaded == []
    for endpoint, payload in judges.requests:
        if (payload or {}).get("model") in (D1, TEV) and endpoint not in ("show", "/v1/systemone"):
            assert payload["keep_alive"] == 0  # only ever unloaded through the other routes


def test_preflight_rejects_a_judge_without_the_decision_capability(judges, capsys):
    judges.add(D1, capabilities=("completion",))
    assert cli.main(["preflight", "omp-judge", "judge", "--allow-dirty", "--static"]) == 1
    assert "missing capabilities ['decision']" in capsys.readouterr().out


def test_bench_and_report(judges, capsys, tmp_path):
    code = cli.main(["bench", "omp-judge", "judge", "--allow-dirty", "--json"])
    assert code == 0
    run_id = json.loads(capsys.readouterr().out)["run_id"]
    sent = [p for e, p in judges.requests if e == "/v1/systemone" and p["model"] == D1]
    assert set(sent[-1]) == {"model", "state", "questions", "keep_alive"}
    asked = [p for e, p in judges.requests if e == "chat"][-1]
    assert asked["think"] is False and asked["options"]["temperature"] == 0 and "questions" not in asked

    family, run = model.load_any("omp-judge"), runs.read_directory(tmp_path / run_id)
    f = facts.compute(family, [run])
    total = f["summary"]["Hercules"]["decisions"]
    d1, tev, e4b, e2b = (total[a] for a in ("d1-3b", "tev1", "gemma-e4b", "gemma-e2b"))
    assert d1["right"] == d1["planned"] == 180 and d1["hardest_right"] == d1["hardest_planned"] == 14 * 3
    assert d1["first_request_s"] is not None and d1["in_time"] == 180
    assert tev["too_low"] == 0 and tev["too_high"] + tev["right"] == 180 and tev["hardest_right"] == 42
    assert e4b["too_high"] == 0 and e4b["too_low"] + e4b["right"] == 180 and e4b["hardest_right"] == 0
    assert e4b["off_by_two"] >= 42
    assert e2b["no_answer"] == 180 and e2b["median_s"] is None
    # Three ladders of one prompt are one task, not three.
    assert {c["tasks"] for c in f["comparisons"]} == {60}

    outputs = report.build(family, [run])
    text = outputs[family.path / "report.md"]
    assert "| D1 3B Q8_0 | `d1:3b-q8_0` | 180/180 | 0 | 0 | 0 | 0 | 42/42 |" in text
    assert "Checks passed" not in text and "Decode t/s" not in text
    assert "| `vague-hangs` | all | xhigh | ✓ | ✓ | low | none |" in text


def test_a_failed_request_counts_as_no_answer():
    trial = {**TRIAL, "id": "x", "limit_s": 4.0}
    row = decisions.score(runs.ModelRun("a", "a", "a", {}, {"x": {"trial_id": "x", "error": "boom"}}), [trial])
    assert row["no_answer"] == 1 and row["right"] == 0 and row["median_s"] is None


def test_other_families_get_no_decision_keys():
    family = model.load("qwen4")
    f = json.loads((family.path / "facts.json").read_text())
    assert "decisions" not in f and all("decisions" not in s for s in f["summary"].values())
