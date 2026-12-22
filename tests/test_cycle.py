"""The whole cycle in a scratch repository: new, setup, bench, publish, report, select, cleanup."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from lab import cleanup, cli, model, paths, preflight, publish, registry, report, runner
from lab.verify import weight_digests
from lab.paths import ROOT
from test_bench import smart_reply


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch, fake_ollama):
    remote, work = tmp_path / "origin.git", tmp_path / "work"
    git("init", "-q", "--bare", str(remote), cwd=tmp_path)
    git("init", "-q", "-b", "main", str(work), cwd=tmp_path)
    for args in (("config", "user.email", "t@example.com"), ("config", "user.name", "t"),
                 ("remote", "add", "origin", str(remote))):
        git(*args, cwd=work)
    for item in (".gitattributes", ".gitignore"):
        shutil.copy(ROOT / item, work)
    shutil.copytree(ROOT / "scripts", work / "scripts")
    (work / "models").mkdir()
    git("add", "-A", cwd=work)
    git("commit", "-qm", "init", cwd=work)
    git("push", "-q", "-u", "origin", "main", cwd=work)
    models, runs = work / "models", work / "runs"
    for module, names in ((paths, ("ROOT", "MODELS", "RUNS")), (model, ("MODELS",)), (cli, ("ROOT", "MODELS")),
                          (preflight, ("ROOT", "RUNS")), (runner, ("ROOT", "RUNS")), (publish, ("ROOT", "MODELS", "RUNS")),
                          (cleanup, ("ROOT", "RUNS")), (report, ("ROOT",))):
        for name in names:
            monkeypatch.setattr(module, name, {"ROOT": work, "MODELS": models, "RUNS": runs}[name])
    monkeypatch.setattr(registry, "PATH", work / "docs" / "models.md")
    fake_ollama.reply = smart_reply
    return work


def lab(capsys, *argv):
    code = cli.main([*argv, "--json"])
    out = capsys.readouterr()
    assert code == 0, f"lab {' '.join(argv)} -> {code}\n{out.out}\n{out.err}"
    return json.loads(out.out) if out.out.strip() else None


def test_full_cycle(repo, capsys, fake_ollama, monkeypatch):
    work = repo
    lab(capsys, "new", "toy", "--summary", "Toy model", "--candidate", "small=toy:1b-q4",
        "--candidate", "big=toy:1b-q8", "--yes")
    git("add", "-A", cwd=work)
    git("commit", "-qm", "add toy", cwd=work)

    real_run = subprocess.run

    def fake_scripts(command, **kwargs):
        if command[0] == "bash":  # a setup.sh: pretend it installed its tag
            text = open(command[1]).read()
            for line in text.splitlines():
                if line.startswith("pull "):
                    fake_ollama.add(line.split()[1])
                elif line.startswith("create "):  # a served tag: FROM its candidate, sharing its blobs
                    modelfile = (Path(command[1]).parent / "Modelfile").read_text()
                    fake_ollama.derive(line.split()[1], modelfile.split()[1])
            return subprocess.CompletedProcess(command, 0)
        if command[0] == "docker":
            if command[-2:-1] == ["rm"] or "rm" in command:
                fake_ollama.models.pop(command[-1], None)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_scripts)
    plan = lab(capsys, "setup", "toy", "--yes")
    assert all(p["ready"] for p in plan["plan"])

    result = lab(capsys, "bench", "toy", "smoke")
    assert result["status"] == "complete"
    run_id = result["run_id"]
    lab(capsys, "publish", run_id, "--yes")

    lab(capsys, "report", "toy")
    report_path = work / "models/toy/report.md"
    text = report_path.read_text()
    for heading in ("Decision", "Highlights", "Interpretation and limits"):
        start = text.index(f"## {heading}\n")
        todo = text.index("<!-- lab:todo", start)
        text = text[:todo] + f"Written for `{run_id}`." + text[text.index("-->", todo) + 3:]
    report_path.write_text(text)
    assert lab(capsys, "report", "toy", "--check")["ok"]

    # The report regenerated but is uncommitted; benchmarking must still be allowed.
    lab(capsys, "preflight", "toy", "smoke", "--static")

    selected = lab(capsys, "select", "toy", "small", "--as", "agent", "--use", "Toy agent", "--yes")
    assert all(p["ready"] for p in selected["plan"])
    # select pinned the weights the run measured.
    pinned = model.load("toy").candidates["small"].weights
    assert pinned and list(pinned) == weight_digests(fake_ollama.models["toy:1b-q4"]["show"])
    assert "toy:small-agent" in (work / "docs/models.md").read_text()

    plan = lab(capsys, "cleanup", "toy")
    assert plan["tags"] == ["toy:1b-q8"] and plan["runs"] == [run_id]
    lab(capsys, "cleanup", "toy", "--yes")
    assert "toy:1b-q8" not in fake_ollama.models and "toy:small-agent" in fake_ollama.models
    assert not (work / "runs" / run_id).exists()
