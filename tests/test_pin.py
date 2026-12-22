import json
import shutil
import subprocess

import pytest

from lab import cli, model, pin, preflight
from lab.model import ConfigError
from lab.paths import ROOT
from test_bench import smart_reply

Q8 = "flint-1.1:unsloth-q8_0"
Q8_WEIGHTS = ("sha256:32f914d5bc3c8762f4fa4b4c3565042350365db79d51e9e523b6fb509ae6684b",)
NEWER = ("sha256:" + "ab" * 32,)


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_repository_pins_the_benchmarked_q8():
    assert model.load("flint-1.1").candidates["q8"].weights == Q8_WEIGHTS


def test_set_weights_inserts_then_replaces():
    text = '[candidates.a]\ntag = "a"\n\n[candidates.b]\ntag = "b"\n'
    once = pin.set_weights(text, "a", ("sha256:" + "1" * 64,))
    assert once == f'[candidates.a]\ntag = "a"\nweights = ["sha256:{"1" * 64}"]\n\n[candidates.b]\ntag = "b"\n'
    twice = pin.set_weights(once, "a", ("sha256:" + "2" * 64, "sha256:" + "3" * 64))
    assert twice.count("weights =") == 1 and "2222" in twice and "1111" not in twice
    last = pin.set_weights(text, "b", ("sha256:" + "4" * 64,))
    assert last.endswith(f'tag = "b"\nweights = ["sha256:{"4" * 64}"]\n')
    with pytest.raises(ValueError):
        pin.set_weights(text, "c", ())


def test_malformed_weights_are_rejected(tmp_path):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / "model.toml").write_text('family = "toy"\n[candidates.a]\ntag = "toy:a"\nweights = ["abc"]\n')
    with pytest.raises(ConfigError, match="sha256"):
        model.load("toy", root=tmp_path)


def test_preflight_refuses_newer_weights(fake_ollama, capsys, monkeypatch, tmp_path):
    fake_ollama.add(Q8, weights=NEWER)
    fake_ollama.reply = smart_reply
    monkeypatch.setattr(preflight, "RUNS", tmp_path)
    code, out, _ = run(capsys, "preflight", "flint-1.1", "smoke", "--allow-dirty", "--json")
    install = next(r for r in json.loads(out)["results"] if r["group"] == "install")
    assert code == 1 and install["status"] == "fail"
    assert "not the pinned 32f914d5bc3c" in install["detail"] and "new candidate" in install["detail"]
    assert not any(e in ("generate", "chat") for e, _ in fake_ollama.requests)


def test_setup_flags_a_served_tag_built_from_other_weights(fake_ollama, capsys, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 0))
    fake_ollama.add(Q8, weights=NEWER)
    fake_ollama.derive("flint-1.1:40b-a2b-q8-agent", Q8)
    code, out, _ = run(capsys, "setup", "flint-1.1", "--serve", "agent", "--yes", "--json")
    plan = json.loads(out)["plan"]
    assert code == 1 and not plan[0]["ready"]
    assert any("not the pinned" in p for p in plan[0]["problems"])


@pytest.fixture
def family_copy(tmp_path, monkeypatch):
    root = tmp_path / "models"
    shutil.copytree(ROOT / "models" / "flint-1.1", root / "flint-1.1")
    for module in (model, cli):
        monkeypatch.setattr(module, "MODELS", root)
    return root / "flint-1.1"


def test_pin_is_a_dry_run_then_writes(family_copy, capsys):
    code, out, _ = run(capsys, "pin", "flint-1.1", "q4", "--json")
    (q4,) = json.loads(out)["pins"]
    assert code == 0 and q4["changes"] and q4["runs"] == ["flint-screen-20261219T012405Z", "flint-long-20261219T012405Z"]
    assert not model.load("flint-1.1").candidates["q4"].weights
    code, _, _ = run(capsys, "pin", "flint-1.1", "q4", "--yes")
    assert code == 0 and model.load("flint-1.1").candidates["q4"].weights == tuple(q4["weights"])


def test_pin_fails_without_evidence(family_copy, capsys):
    shutil.rmtree(family_copy / "runs")
    code, out, _ = run(capsys, "pin", "flint-1.1", "--json")
    assert code == 1 and "no archived run" in json.loads(out)["pins"][0]["problem"]
