import json
import shutil

import pytest

from lab import check, cli, model, quants, registry, trials, updates
from lab.paths import ROOT
from test_setup_scripts import run_stubbed

FAMILY = "qwen3.8-flash-next"
OLD = "f547710bbef973955bfaeaa89ad8e31ccae9e67c"
HEAD = "f5d175de2cf7f720d45d6064019a81fcf056e986"
SHARD = "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-{:05d}-of-{:05d}.gguf"


def shards(n, seed):
    return {SHARD.format(i, n): f"{seed}{i}".ljust(64, "0") for i in range(1, n + 1)}


@pytest.fixture
def upstream(monkeypatch):
    trees = {OLD: shards(3, "a"), HEAD: shards(4, "b")}

    def get_json(url, accept="application/json"):
        if url.endswith("/revision/main"):
            return {"sha": HEAD}
        rev = url.split("/tree/")[1].split("?")[0]
        return [{"type": "file", "path": p, "lfs": {"oid": oid, "size": 1}} for p, oid in trees[rev].items()]

    for module in (updates, quants):
        monkeypatch.setattr(module, "get_json", get_json)
    return trees


@pytest.fixture
def models(tmp_path, monkeypatch):
    root = tmp_path / "models"
    for name in (FAMILY, "flint-1.1"):
        shutil.copytree(ROOT / "models" / name, root / name,
                        ignore=shutil.ignore_patterns("charts", "report.md", "facts.json"))
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    for module in (model, cli):
        monkeypatch.setattr(module, "MODELS", root)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "PATH", tmp_path / "docs" / "models.md")
    return root


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_adopt_is_a_dry_run(models, upstream, capsys):
    before = (models / FAMILY / "model.toml").read_text()
    code, out, _ = run(capsys, "adopt", FAMILY, "iq4", "--json")
    plan = json.loads(out)
    assert code == 0 and plan["dry_run"] and plan["new"] == "iq4-f5d175"
    assert (models / FAMILY / "model.toml").read_text() == before
    assert not (models / FAMILY / "candidates" / "iq4-f5d175").exists()


def test_adopt_writes_a_candidate_at_the_new_revision(models, upstream, capsys, tmp_path):
    code, out, err = run(capsys, "adopt", FAMILY, "iq4", "--yes")
    assert code == 0, out + err
    assert f"lab bench {FAMILY} update-iq4-f5d175" in out
    family = model.load(FAMILY)
    assert check.problems(family) == []
    new = family.candidates["iq4-f5d175"]
    assert new.tag == "qwen3.8-flash-next:ud-iq4-xs-f5d175" and not new.weights and not new.default
    assert new.imports == (f"imports/{FAMILY}/{HEAD}/UD-IQ4_XS",)
    assert new.expect == family.candidates["iq4"].expect
    modelfile = (new.path / "Modelfile").read_text()
    assert f"/{HEAD}/" in modelfile and "-of-00004.gguf" in modelfile and OLD not in modelfile

    suite = family.suites["update-iq4-f5d175"]
    assert suite.candidates == ("iq4", "iq4-f5d175") and suite.blocks == family.suites["quick"].blocks
    assert trials.build(family, suite)

    stubs = tmp_path / "stub"
    stubs.mkdir()
    log = run_stubbed(stubs, new.setup_script)
    assert f"hf download unsloth/Qwen3.8-Flash-Next-GGUF --revision {HEAD}" in log
    assert "-of-00004.gguf" in log and "sh qwen3.8-flash-next:ud-iq4-xs-f5d175" in log


def test_adopt_refuses_what_has_no_update(models, upstream, capsys):
    code, _, err = run(capsys, "adopt", FAMILY, "iq3")
    assert code == 1 and "no upstream update" in err


def test_adopt_refuses_pulled_candidates_before_any_request(models, capsys, monkeypatch):
    monkeypatch.setattr(updates, "get_json", lambda *a, **k: pytest.fail("contacted upstream"))
    code, _, err = run(capsys, "adopt", "flint-1.1", "q6")
    assert code == 1 and "Move it to hf_download" in err
    code, _, err = run(capsys, "adopt", "flint-1.1", "q4")
    assert code == 1 and "ollama cp flint-1.1:40b-a2b-q4_K_M" in err


def test_adopt_refuses_an_existing_alias(models, upstream, capsys):
    code, _, err = run(capsys, "adopt", FAMILY, "iq4", "--as", "iq3")
    assert code == 1 and "already has a candidate 'iq3'" in err
