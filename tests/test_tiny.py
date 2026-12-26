import dataclasses
import json
import re

import pytest

from lab import facts, grading, latency, model, report, runner, runs, short, trials
from lab.cases import SETS, tiny

TITLES = tiny.load("titles.toml")
CAPTIONS = tiny.load("captions.toml")


def outcome(kind, expected, content, **response):
    trial = {"kind": kind, "case": "made-up", "expected": expected,
             "payload": {"messages": [{"role": "user", "content": "made up"}]}}
    return grading.grade(trial, {"response": {"message": {"content": content}, "done_reason": "stop", **response}})


def title(content, *must):
    return outcome("title", {"must": list(must)} if must else {"none": True}, content)


def caption(content, must=("tests",), never=()):
    return outcome("caption", {"must": list(must), "never": list(never)}, content)


@pytest.mark.parametrize("item", TITLES, ids=lambda i: i["id"])
def test_title_labels(item):
    assert item.keys() <= {"id", "message", "must", "good", "none"}
    assert len(item["message"].strip()) <= 2000
    if item.get("none"):
        assert not {"must", "good"} & item.keys()
    else:
        assert title(item["good"] + "</title>", *item["must"]) == "passed"
        assert title("none</title>", *item["must"]) == "incorrect"


@pytest.mark.parametrize("item", CAPTIONS, ids=lambda i: i["id"])
def test_caption_labels(item):
    assert item.keys() <= {"id", "text", "calls", "must", "never", "good"}
    assert caption(item["good"], item["must"], item.get("never", [])) == "passed"
    for pattern in item.get("never", []):
        re.compile(pattern)
    for call in item["calls"]:
        assert len(call["result"].splitlines()) <= 80  # OMP cuts longer results


def test_case_ids_and_descriptions():
    for name, items in (("omp-title", TITLES), ("omp-caption", CAPTIONS)):
        ids = [i["id"] for i in items]
        assert len(ids) == len(set(ids))
        assert str(len(ids)) in SETS[name].description


def test_title_as_omp_reads_it():
    assert title("Fix websocket reconnect loop</title>", "websocket") == "passed"
    assert title("Fix websocket loop</title>\n\n</title>", "websocket") == "passed"
    assert title("<title>Fix websocket loop</title>", "websocket") == "passed"
    assert title("<think>hm</think>\n<title>Fix websocket loop</title>", "websocket") == "passed"
    assert title('{"title": "Fix websocket loop"}', "websocket") == "passed"
    assert title("Fix loop</title>", "loop") == "passed"
    assert title("Set login page verify code interval to 60 seconds</title>", "code") == "passed"
    assert title("Fix the login page</title>", "websocket") == "incorrect"
    assert title("Fix retry queue dropping jobs</title>", "queue") == "malformed"  # the prompt's own example
    assert title("Sure! " + "word " * 13, "word") == "malformed"
    assert title("", "word") == "malformed"


def test_declining_to_name():
    for reply in ("none</title>", "None</title>", "<title>none</title>", "<title/>", '"none".</title>'):
        assert title(reply) == "passed", reply
    assert title("Identify missing code snippet</title>") == "incorrect"
    assert title("..") == "malformed"


def test_chinese_words_are_counted_in_pairs():
    assert short.word_count("驗證碼倒數改為 60 秒") == 5
    assert short.word_count("Fix 登入 page") == 3


def test_punctuation_is_not_a_word():
    assert short.word_count("Tests passed — 31 pass → done") == 5


def test_caption_as_omp_reads_it():
    assert caption("- **2 tests failed**: `parse` rejects empty files.") == "passed"
    assert short.read_caption("Caption: \"Done.\"") == "Done"
    assert short.read_caption("Moved src/**/*.ts") == "Moved src/**/*.ts"
    assert caption("Tests passed\nEverything is fine") == "passed"
    assert caption("tests " * 20) == "passed"
    assert caption("tests " * 21) == "misformatted"
    reply = lambda text: {"message": {"content": text}}  # noqa: E731
    assert short.off_length({"kind": "caption"}, reply("a " * 13)) and not short.off_length({"kind": "caption"}, reply("a " * 12))
    assert short.off_length({"kind": "title"}, reply("Fix loop")) and not short.off_length({"kind": "title"}, reply("none"))
    assert caption("All tests pass", never=["all .*pass"]) == "incorrect"
    assert caption("Ran bash") == "incorrect"
    assert caption("  \n") == "malformed"


def test_truncated_and_leaked():
    # OMP reads a reply that hit the output limit like any other.
    assert outcome("title", {"must": ["a"]}, "Add a b</title>\n\nHere is", done_reason="length") == "passed"
    assert outcome("title", {"must": ["a"]}, "", done_reason="length") == "truncated"
    assert outcome("caption", {"must": ["a"], "never": []}, "", done_reason="length") == "truncated"
    assert outcome("caption", {"must": ["a"], "never": []}, "") == "malformed"
    assert short.leaked({"message": {"content": "x", "thinking": "hm"}})
    assert short.leaked({"message": {"content": "hm</think>x"}})
    assert not short.leaked({"message": {"content": "x", "thinking": ""}})


def test_requests_match_omp():
    block = model.Block(cases=("omp-title", "omp-caption"), contexts=(8192,), output=512)
    suite = model.Suite("tiny", "", (), (block,), "off")
    family = model.Family("x", "", None, {"temperature": 0}, {}, {}, {}, None)
    built = {t["case"]: t for t in trials.build(family, suite)}
    first = built["title-plain-dark-mode"]["payload"]["messages"]
    assert [m["role"] for m in first] == ["system", "user", "assistant"]
    assert first[1]["content"].startswith("<user>\n") and first[2]["content"] == "<title>"
    assert built["title-chat-moved-on"]["payload"]["messages"][1]["content"].startswith("<chat>")
    step = built["caption-fail-port"]
    assert [m["role"] for m in step["payload"]["messages"]] == ["system", "user"] and step["limit_s"] == 15
    assert max(len(t["payload"]["messages"][1]["content"]) for t in built.values()) <= 6000


def test_saved_runs_use_corrected_labels():
    item = next(i for i in TITLES if not i.get("none"))
    saved = {"kind": "title", "case": f"title-{item['id']}", "expected": {"must": ["an old label"]},
             "payload": {"messages": [{"role": "system", "content": tiny.TITLE_SYSTEM},
                                      {"role": "user", "content": tiny.title_message(item["message"])}]}}
    record = {"response": {"message": {"content": item["good"]}, "done_reason": "stop"}}
    assert grading.grade(saved, record) == "passed"
    saved["payload"]["messages"][1]["content"] += " changed"
    assert grading.grade(saved, record) == "incorrect"


# --- latency -------------------------------------------------------------------

def saved(walls, content="Tests pass", **extra):
    """A caption run with one reply per time; None is a failed request."""
    planned = [{"id": str(i), "kind": "caption", "case": "x", "expected": {"must": ["tests"], "never": []}, "limit_s": 15.0,
                "payload": {"messages": [{"role": "user", "content": "x"}]}} for i in range(len(walls))]
    records = {str(i): {"trial_id": str(i), "error": "boom"} if wall is None else
               {"trial_id": str(i), "wall_seconds": wall, "response": {"message": {"content": content, **extra}}}
               for i, wall in enumerate(walls)}
    return runs.ModelRun("a", "a", "a", {"first_request": {"wall_seconds": 2.184}}, records), planned


def test_latency_counts_late_failed_and_leaked():
    row = latency.score(*saved([0.2, 15.0, 15.1, None]))
    assert (row["planned"], row["passed"], row["late"], row["leaked"]) == (4, 3, 2, 0)
    assert (row["first_request_s"], row["median_s"], row["p95_s"], row["max_s"]) == (2.18, 15.0, 15.1, 15.1)
    assert latency.score(*saved([0.2], thinking="Hmm"))["leaked"] == 1
    assert latency.score(*saved([0.2]), cold=False)["first_request_s"] is None
    assert latency.score(*saved([None]))["median_s"] is None
    twenty = latency.score(*saved([*[0.1] * 19, 9.0]))
    assert (twenty["p95_s"], twenty["max_s"]) == (0.1, 9.0)


def test_bench_times_the_first_request_apart(fake_ollama, tmp_path):
    from lab.ollama import Ollama
    base = model.load("qwen4")
    alias, candidate = next(iter(base.candidates.items()))
    block = dataclasses.replace(next(iter(base.suites.values())).blocks[0], cases=("omp-title", "omp-caption"),
                                contexts=(32768,), output=1024, repeats=1, options={}, params={})
    suite = dataclasses.replace(next(iter(base.suites.values())), blocks=(block,))
    fake_ollama.add(candidate.tag)
    fake_ollama.reply = lambda endpoint, payload: {"message": {"role": "assistant", "content": "none"}}
    planned = trials.build(base, suite)
    manifest = {"digest": fake_ollama.models[candidate.tag]["digest"]}
    assert runner.run_model(Ollama(fake_ollama.url), candidate, {"manifest": manifest}, planned, False, tmp_path, lambda *_: None)
    asked = [p for e, p in fake_ollama.requests if e == "chat" and p.get("keep_alive") != 0]
    assert len(asked) == len(planned) + 1 and asked[0] == asked[1]

    files = {f"{alias}/{p.name}": p.read_bytes() for p in (tmp_path / alias).iterdir()}
    metadata = json.loads(files[f"{alias}/model.json"])
    records = {r["trial_id"]: r for r in map(json.loads, files[f"{alias}/results.jsonl"].decode().splitlines())}
    info = {"run_id": "r", "suite": "title", "status": "complete", "started_at": "2026-12-26T00:00:00", "models": {alias: candidate.tag}}
    run = runs.Run("r", base.name, "title", info, planned, {alias: runs.ModelRun(alias, candidate.tag, alias, metadata, records)})
    f = facts.compute(dataclasses.replace(base, summary_runs=()), [run])
    title, caption = f["short_jobs"]
    assert title["passed"] == 5 and title["planned"] == 41 and title["late"] is None and title["first_request_s"] is not None
    assert caption["planned"] == 29 and caption["late"] == 0 and caption["first_request_s"] is None
    text = "\n".join([*report.block_glance(f), *report.block_results(f)])
    assert text.count("| title | 5/41 |") == 3 and "0 (over 15 s)" in text
