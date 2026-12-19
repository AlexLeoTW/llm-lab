import json
import subprocess

import pytest

from lab import cli, model


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_list_json_reports_install_state(fake_ollama, capsys):
    fake_ollama.add("hf.co/unsloth/flint-v1.1-GGUF:Q8_0")
    code, out, _ = run(capsys, "list", "flint-1.1", "--json")
    assert code == 0
    states = {c["alias"]: c["installed"] for c in json.loads(out)[0]["candidates"]}
    assert states["q8"] is True and states["q4"] is False


def test_missing_family_without_tty_lists_choices(capsys):
    code, _, err = run(capsys, "setup")
    assert code == 2 and "flint-1.1" in err


def test_unknown_alias_fails_before_contacting_ollama(fake_ollama, capsys):
    code, _, err = run(capsys, "setup", "flint-1.1", "q5")
    assert code == 2 and "Choose from" in err
    assert fake_ollama.requests == []


def test_setup_is_a_dry_run_by_default(fake_ollama, capsys, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("ran a script"))
    fake_ollama.add("hf.co/unsloth/flint-v1.1-GGUF:Q8_0")
    code, out, _ = run(capsys, "setup", "flint-1.1", "q4", "q8", "--json")
    plan = {p["target"]: p for p in json.loads(out)["plan"]}
    assert code == 0
    assert plan["candidate q8"]["ready"] is True
    assert plan["candidate q4"]["ready"] is False
    assert plan["candidate q4"]["actions"] == ["pull flint-1.1:40b-a2b-q4_K_M"]


def test_setup_yes_runs_only_missing_and_verifies(fake_ollama, capsys, monkeypatch):
    ran = []

    def fake_run(command, **kwargs):
        ran.append(command[1])
        fake_ollama.add("flint-1.1:40b-a2b-q4_K_M")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    fake_ollama.add("hf.co/unsloth/flint-v1.1-GGUF:Q8_0")
    code, out, _ = run(capsys, "setup", "flint-1.1", "q4", "q8", "--yes")
    assert code == 0, out
    assert len(ran) == 1 and ran[0].endswith("candidates/q4/setup.sh")


def test_setup_reports_wrong_renderer(fake_ollama, capsys, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 0))
    fake_ollama.add("inkling-bench:ud4", capabilities=("completion", "tools", "thinking"), renderer="gguf")
    code, out, _ = run(capsys, "setup", "inkling-2-mini", "ud4", "--yes")
    assert code == 1
    assert "renderer is 'gguf', expected 'inkling2'" in out


def test_check_flags_tag_mismatch(tmp_path, monkeypatch):
    family = model.load("flint-1.1")
    from lab import check
    assert check.problems(family) == []
    import dataclasses
    broken = dataclasses.replace(family.candidates["q4"], tag="flint-1.1:other")
    family.candidates["q4"] = broken
    assert any("never mentions its tag" in p for p in check.problems(family))
