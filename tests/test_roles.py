"""Roles: one quant from each of several model folders, compared for a job."""

import json
import shutil

import pytest

from lab import check, cleanup, cli, facts, hosts, model, pin, publish, registry, report, runs
from lab.ollama import Ollama
from lab.paths import ROOT

ROLE = "omp-judge"
JUDGES = ("d1-3b", "tev1-0.8b", "gemma4-e4b", "gemma4-e2b")


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """The judges and their role in a scratch folder. Returns a function that edits role.toml."""
    for name in JUDGES:
        shutil.copytree(ROOT / "models" / name, tmp_path / "models" / name)
    shutil.copytree(ROOT / "roles" / ROLE, tmp_path / "roles" / ROLE)
    for module in (model, cli, publish):
        monkeypatch.setattr(module, "MODELS", tmp_path / "models")
    toml = tmp_path / "roles" / ROLE / "role.toml"

    def edit(old, new):
        assert old in toml.read_text()
        toml.write_text(toml.read_text().replace(old, new, 1))
        return model.load_role(ROLE)
    return edit


def test_every_role_is_valid():
    assert model.roles()
    for name in model.roles():
        role = model.load_any(name)
        assert check.problems(role) == [] and name not in model.families()


def test_candidates_come_from_the_model_folders():
    role, e4b = model.load_role(ROLE), model.load("gemma4-e4b")
    c = role.candidates["gemma-e4b"]
    assert (c.tag, c.setup_script) == (e4b.candidates["q4"].tag, e4b.candidates["q4"].setup_script)
    assert role.candidates["d1-3b"].weights == model.load("d1-3b").candidates["q8"].weights != ()
    assert [p.name for p in role.sources] == [ROLE, *JUDGES] and e4b.sources == [e4b.path]


@pytest.mark.parametrize("old, new, message", [
    ('quant = "q8"', 'quant = "q9"', "unknown candidates for d1-3b: q9"),
    ('quant = "q8"', 'quant = "q8"\ntag = "x"', "tag belongs in the model folder"),
    ('pick = "d1-3b"', 'pick = "d1"', "pick names unknown candidate 'd1'"),
    ('role = "omp-judge"', 'role = "judge"', "must equal the folder name"),
])
def test_bad_role_files(copy, old, new, message):
    with pytest.raises(model.ConfigError, match=message):
        copy(old, new)


def test_a_role_can_relabel_a_quant(copy):
    role = copy('quant = "q8"', 'quant = "q8"\nlabel = "D1 3B"')
    assert role.candidates["d1-3b"].label == "D1 3B" and role.candidates["tev1"].label == model.load("tev1-0.8b").candidates["q8"].label


def test_a_name_cannot_be_both(copy, tmp_path):
    shutil.copytree(tmp_path / "models" / "d1-3b", tmp_path / "models" / ROLE)
    with pytest.raises(model.ConfigError, match="both a model folder and a role"):
        model.load_any(ROLE)


@pytest.mark.parametrize("argv", [["select", ROLE, "d1-3b", "--as", "judge"], ["pin", ROLE], ["adopt", ROLE, "d1-3b"]])
def test_quant_commands_reject_a_role(argv, capsys):
    assert cli.main(argv) == 2
    assert "is a role" in capsys.readouterr().err


def test_archived_run_reports_under_the_role():
    role = model.load_role(ROLE)
    f = facts.compute(role, runs.family_runs(role.path))
    assert {c["reference"] for c in f["comparisons"]} == {role.role.pick}  # not the largest file
    assert f["gaps"] == [] and f["role"]["quants"]["gemma-e4b"] == "gemma4-e4b/q4"
    text = report.build(role)[role.path / "report.md"]
    assert "the current pick" in text and "largest build" not in text and f"(cd roles/{ROLE}/runs" in text


def test_a_changed_quant_or_host_is_a_gap(copy):
    role = copy('model = "gemma4-e4b"\nquant = "q4"', 'model = "gemma4-e4b"\nquant = "qat"')
    gaps = facts.compute(role, runs.family_runs(role.path))["gaps"]
    assert len(gaps) == 1 and "now names gemma4:e4b-it-qat" in gaps[0]
    role = copy('host = "mini"', 'host = "hercules"')
    assert any("no archived run was recorded on this role's host" in g
               for g in facts.compute(role, runs.family_runs(role.path))["gaps"])


def test_role_runs_are_evidence_for_a_pin(copy, tmp_path):
    shutil.rmtree(tmp_path / "models" / "gemma4-e4b" / "runs", ignore_errors=True)  # leave only the role's run
    p, = pin.plan(model.load("d1-3b"), ["q8"])
    assert p.problem is None and not p.changes and p.runs[0].startswith("omp-judge-")
    q4, qat = pin.plan(model.load("gemma4-e4b"), ["q4", "qat"])
    assert q4.changes and qat.problem  # the role measured q4 only


def test_cleanup_keeps_the_pick(copy, fake_ollama, monkeypatch):
    for name in JUDGES:
        for c in model.load(name).candidates.values():
            fake_ollama.add(c.tag)
    monkeypatch.setattr(hosts, "current", lambda: hosts.get("mini"))
    plan = cleanup.plan(Ollama(fake_ollama.url), model.load_role(ROLE), [], False)
    assert "d1:3b-q8_0" in plan.keep and "d1:3b-q8_0" not in plan.tags and "tev1:0.8b" in plan.tags
    plan = cleanup.plan(Ollama(fake_ollama.url), model.load("d1-3b"), [], False)
    assert plan.tags == []
    role = copy('pick = "d1-3b"\n', "")
    plan = cleanup.plan(Ollama(fake_ollama.url), role, [], False)
    assert plan.tags == [] and "has no pick yet" in plan.notes[0]


def test_pages_list_the_pick():
    assert "| omp-judge | Mini | `d1:3b-q8_0` |" in registry.render()
    mini = registry.render_host(hosts.get("mini"), "https://x/y")
    assert "`d1:3b-q8_0`" in mini and "160/180 | 19 |" in mini and "No served tags" not in mini
    hercules = registry.render_host(hosts.get("hercules"), "https://x/y")
    assert "## Roles" in hercules and "| 4.43 | 361/363 |" in hercules and "Too low" not in hercules


def test_a_run_published_before_its_folder_moved_still_verifies(copy, tmp_path, monkeypatch):
    archive, = (tmp_path / "roles" / ROLE / "runs").glob("*.tar.gz")
    from hashlib import sha256
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"family": ROLE}))
    publish.marker_path(run).write_text(json.dumps({
        "pushed": True, "commit": "abc", "archive": f"models/{ROLE}/runs/{archive.name}",
        "sha256": sha256(archive.read_bytes()).hexdigest()}))
    monkeypatch.setattr(publish, "ROOT", tmp_path)
    monkeypatch.setattr(publish, "git", lambda *a, **k: "origin/main" if a[0] == "branch" else "")
    assert publish.verified_published(run) == (True, "pushed in abc")
