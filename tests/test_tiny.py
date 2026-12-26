import re

import pytest

from lab import grading, model, short, trials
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
    assert title("Fix loop</title>", "loop") == "misformatted"
    assert title("Set login page verify code interval to 60 seconds</title>", "code") == "misformatted"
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


def test_caption_as_omp_reads_it():
    assert caption("- **2 tests failed**: `parse` rejects empty files.") == "passed"
    assert short.read_caption("Caption: \"Done.\"") == "Done"
    assert short.read_caption("Moved src/**/*.ts") == "Moved src/**/*.ts"
    assert caption("Tests passed\nEverything is fine") == "misformatted"
    assert caption("tests " * 13) == "misformatted"
    assert caption("All tests pass", never=["all .*pass"]) == "incorrect"
    assert caption("Ran bash") == "incorrect"
    assert caption("  \n") == "malformed"


def test_truncated_and_leaked():
    assert outcome("title", {"must": ["a"]}, "Add a b", done_reason="length") == "truncated"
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
