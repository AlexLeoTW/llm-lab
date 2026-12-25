from base64 import b64decode
from hashlib import sha256
import json

import pytest

from lab import cases, cli, grading, host, model, preflight, trials
from lab.paths import ROOT

IQ4 = "inkling-2-mini:26b-a5b-iq4_NL"
# A changed image needs a new case id, not a new hash here.
IMAGE_SHA256 = {
    "vision-chart": "5e40ff7c3a33e19a37e8319fab6e83bc13af58de3bffae2fef0a5608fda8baa0",
    "vision-code": "f499cae0ff9eea4102212c34f241a3a3554fcb7a7d941ae2d19e27551cdd61a5",
    "vision-screenshot": "e9bc9def8c8760db8f23efff4c9c3240acc7f9c7394c28e7c8eaebb7522aa9f6",
    "vision-shapes": "fb1e5309f8ac31e08a24db91744ec4202d1f36c2eef1b83d158e983626dcd0a3",
    "vision-subtitle-en": "b8f12c2164703cf46a0c09647b078e868beebabc159ac1eb7ec801554e7834ad",
    "vision-subtitle-zh": "02928e10883913e714e226e34717ea4d67d5f7ab8a3853c8ec3eec6c1ac15b70",
}


def vision_cases():
    return cases.SETS["vision"](32768, 4096, 1, {})


def test_images_are_the_pinned_ones():
    assert {c.id: sha256(c.images[0]).hexdigest() for c in vision_cases()} == IMAGE_SHA256


@pytest.mark.parametrize("name", ["inkling-2-mini", "muse-glimmer-1.5"])
def test_trials_carry_the_exact_image(name):
    family = model.load(name)
    built = trials.build(family, family.suite("vision"))
    assert len(built) == 6 * 3
    for trial in json.loads(json.dumps(built)):  # as read back from trials.jsonl
        message, = trial["payload"]["messages"]
        image = b64decode(message["images"][0], validate=True)
        assert sha256(image).hexdigest() == IMAGE_SHA256[trial["case"]]
        assert trial["payload"]["options"]["draft_num_predict"] == 4


def test_simplified_chinese_does_not_pass():
    case, = [c for c in vision_cases() if c.id == "vision-subtitle-zh"]
    trial = trials._trial(case, "vision", 32768, 1, {})
    reply = lambda text: {"response": {"message": {"content": json.dumps(text, ensure_ascii=False)}}}  # noqa: E731
    assert grading.grade(trial, reply("鑰匙不在抽屜裡而是在鋼琴下面")) == "passed"
    assert grading.grade(trial, reply("钥匙不在抽屉里而是在钢琴下面")) == "incorrect"


def test_text_trials_have_no_images_key():
    family = model.load("inkling-2-mini")
    assert all("images" not in t["payload"]["messages"][0] for t in trials.build(family, family.suite("quick")))


def test_generate_cases_cannot_carry_images():
    case = cases.Case(id="x", kind="vision", prompt="?", endpoint="generate", images=(b"png",))
    with pytest.raises(ValueError, match="chat endpoint"):
        trials._trial(case, "vision", 32768, 1, {})


def test_vision_answers_are_graded_as_json():
    family = model.load("inkling-2-mini")
    for trial in trials.build(family, family.suite("vision")):
        reply = lambda value: {"response": {"message": {"content": json.dumps(value)}}}  # noqa: E731
        assert grading.grade(trial, reply(trial["expected"])) == "passed"
        assert grading.grade(trial, reply("wrong")) == "incorrect"
        assert grading.grade(trial, {"error": "HTTP 500"}) == "request_error"


@pytest.fixture
def inkling(fake_ollama, monkeypatch, tmp_path):
    def add(*capabilities):
        fake_ollama.add(IQ4, capabilities=("completion", "tools", "thinking", *capabilities), renderer="inkling2",
                        parser="inkling2", thinking={"values": ["high"]})
        return fake_ollama
    monkeypatch.setattr(preflight, "RUNS", tmp_path)
    return add


def test_preflight_fails_without_the_vision_capability(inkling, capsys):
    fake = inkling()
    code = cli.main(["preflight", "inkling-2-mini", "vision", "--allow-dirty", "--json"])
    install, = [r for r in json.loads(capsys.readouterr().out)["results"] if r["group"] == "install"]
    assert code == 1 and install["status"] == "fail" and "lacks the vision capability" in install["detail"]
    assert not any(endpoint in ("generate", "chat") for endpoint, _ in fake.requests)


def test_preflight_ignores_vision_for_text_suites(inkling, capsys):
    inkling()
    cli.main(["preflight", "inkling-2-mini", "draft", "--allow-dirty", "--static", "--json"])
    install, = [r for r in json.loads(capsys.readouterr().out)["results"] if r["group"] == "install"]
    assert install["status"] == "pass", install


def test_failed_images_still_leave_a_run(inkling, capsys, tmp_path):
    fake = inkling("vision")

    def reply(endpoint, payload):
        messages = payload.get("messages") or [{}]
        if messages[0].get("images"):
            return 500, {"error": "token repeat limit reached"}
        if messages[0].get("content") == preflight.SMOKE_JSON:
            return {"message": {"role": "assistant", "content": "[1, 2, 3]"}}
        return None

    fake.reply = reply
    out = tmp_path / "run"
    cli.main(["bench", "inkling-2-mini", "vision", "--allow-dirty", "--json", "--out", str(out)])
    capsys.readouterr()
    assert json.loads((out / "run.json").read_text())["status"] == "partial"
    records = [json.loads(line) for line in (out / "iq4" / "results.jsonl").read_text().splitlines()]
    assert len(records) == 18 and all("token repeat limit" in r["error"] for r in records)


def test_container_settings_keep_llama_variables(monkeypatch):
    outputs = iter(["abc\n", '"ollama/ollama:latest" "sha256:1" ["LLAMA_ARG_MMPROJ_OFFLOAD=0", "HOME=/root"]'])
    monkeypatch.setattr(host.config, "load", lambda: host.config.Local("Hercules", ROOT))
    monkeypatch.setattr(host.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": next(outputs)})())
    assert host.container()["env"] == {"LLAMA_ARG_MMPROJ_OFFLOAD": "0"}
