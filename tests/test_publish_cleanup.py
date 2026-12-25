import json
import re
import shutil
import subprocess

import pytest

from lab import cleanup, cli, config, model, publish
from lab.paths import ROOT


def sh(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A scratch checkout with a bare 'origin', one family, and one finished run."""
    remote, work = tmp_path / "origin.git", tmp_path / "work"
    sh("git", "init", "-q", "--bare", str(remote), cwd=tmp_path)
    sh("git", "init", "-q", "-b", "main", str(work), cwd=tmp_path)
    for args in (("config", "user.email", "t@example.com"), ("config", "user.name", "t"),
                 ("remote", "add", "origin", str(remote))):
        sh("git", *args, cwd=work)
    shutil.copy(ROOT / ".gitattributes", work)
    for name in ("flint-1.1", "inkling-2-mini"):
        shutil.copytree(ROOT / "models" / name, work / "models" / name,
                        ignore=shutil.ignore_patterns("runs", "charts", "report.md", "facts.json"))
    sh("git", "add", "-A", cwd=work)
    sh("git", "commit", "-qm", "init", cwd=work)
    sh("git", "push", "-q", "-u", "origin", "main", cwd=work)
    runs = work / "runs"
    run = runs / "flint-1.1-smoke-20261219T000000Z"
    (run / "q8").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"family": "flint-1.1", "status": "complete",
                                              "finished_at": "x", "run_id": run.name}))
    (run / "q8" / "results.jsonl").write_text("{}\n")
    for module in (publish, cleanup):
        monkeypatch.setattr(module, "ROOT", work)
        monkeypatch.setattr(module, "RUNS", runs)
    monkeypatch.setattr(publish, "MODELS", work / "models")
    monkeypatch.setattr(model, "MODELS", work / "models")
    return work, run


def test_archive_is_reproducible(repo):
    _, run = repo
    assert publish.archive_bytes(run) == publish.archive_bytes(run)


def test_publish_dry_run_changes_nothing(repo, capsys):
    work, run = repo
    assert cli.main(["publish", run.name, "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] and plan["archive"] == f"models/flint-1.1/runs/{run.name}.tar.gz"
    assert not (work / plan["archive"]).exists()


def test_publish_commits_pushes_and_marks(repo, capsys):
    work, run = repo
    assert cli.main(["publish", run.name, "--yes"]) == 0
    archive = work / "models/flint-1.1/runs" / f"{run.name}.tar.gz"
    sums = (archive.parent / "SHA256SUMS").read_text()
    assert archive.name in sums
    log = subprocess.run(["git", "log", "--oneline", "origin/main"], cwd=work, capture_output=True, text=True).stdout
    assert f"chore(runs): add {run.name}" in log
    assert publish.verified_published(run) == (True, publish.verified_published(run)[1])
    # Publishing again is a no-op with the same checksum.
    assert cli.main(["publish", run.name, "--yes"]) == 0


def test_publish_refuses_running_runs(repo, capsys):
    _, run = repo
    (run / "run.json").write_text(json.dumps({"family": "flint-1.1", "status": "running"}))
    assert cli.main(["publish", run.name]) == 1
    assert "still running" in capsys.readouterr().err


def test_unpushed_run_is_not_cleaned(repo):
    _, run = repo
    publish.execute(publish.plan(run.name), push=False, log=lambda m: None)
    assert publish.verified_published(run) == (False, "published without push")


def test_cleanup_keeps_served_tags_and_removes_the_rest(repo, fake_ollama, capsys, monkeypatch):
    work, run = repo
    for tag in ("flint-1.1:unsloth-q8_0", "flint-1.1:40b-a2b-q8-agent", "flint-1.1:40b-a2b-q4_K_M",
                "flint:40b-a2b-q4_1"):
        fake_ollama.add(tag)
    publish.execute(publish.plan(run.name), log=lambda m: None)
    unpublished = run.with_name("flint-1.1-screen-20261219T010000Z")
    shutil.copytree(run, unpublished)

    assert cli.main(["cleanup", "flint-1.1", "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"]
    assert sorted(plan["tags"]) == ["flint-1.1:40b-a2b-q4_K_M", "flint:40b-a2b-q4_1"]
    assert "flint-1.1:unsloth-q8_0" in plan["keep"]
    assert plan["runs"] == [run.name]
    assert plan["skipped_runs"] == {unpublished.name: "not published"}

    calls = []
    real_run = subprocess.run

    def fake_run(command, **kwargs):
        if command[0] != "docker":
            return real_run(command, **kwargs)
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert cli.main(["cleanup", "flint-1.1", "--yes"]) == 0
    assert [c[-1] for c in calls] == ["flint-1.1:40b-a2b-q4_K_M", "flint:40b-a2b-q4_1"]
    assert not run.exists() and unpublished.exists()


def test_cleanup_without_a_pick_keeps_models(repo, fake_ollama, capsys):
    work, _ = repo
    # Inkling now serves a tag; drop it from the scratch copy to get a family with no pick.
    toml = work / "models" / "inkling-2-mini" / "model.toml"
    toml.write_text(re.sub(r"\n\[serve\.[^\]]+\]\n(?:(?!\[).*\n?)*", "\n", toml.read_text()))
    assert not model.load("inkling-2-mini").serve
    fake_ollama.add("inkling-bench:ud4")
    assert cli.main(["cleanup", "inkling-2-mini", "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["tags"] == [] and "serves no tag yet" in plan["notes"][0]


def test_publish_refuses_without_lfs(repo, capsys):
    work, run = repo
    sh("git", "config", "filter.lfs.clean", "cat", cwd=work)
    assert cli.main(["publish", run.name]) == 1
    assert "git lfs install" in capsys.readouterr().err


def test_publish_refuses_plain_blob_archives(repo, capsys):
    work, run = repo
    # A clean filter that passes content through unchanged, as if git-lfs were missing.
    sh("git", "config", "filter.lfs.clean", "cat #git-lfs", cwd=work)
    sh("git", "config", "filter.lfs.process", "", cwd=work)
    sh("git", "config", "filter.lfs.required", "false", cwd=work)
    assert cli.main(["publish", run.name, "--yes"]) == 1
    assert "plain Git object" in capsys.readouterr().err
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=work, capture_output=True, text=True)
    assert staged.stdout == ""
    assert not publish.marker_path(run).exists()


def test_squash_merged_run_is_still_verified(repo):
    work, run = repo
    sh("git", "switch", "-q", "-c", "bench/x", cwd=work)
    publish.execute(publish.plan(run.name), log=lambda m: None)
    # Squash-merge into main, then delete the branch: the marker's commit is on no remote branch.
    sh("git", "switch", "-q", "main", cwd=work)
    sh("git", "merge", "-q", "--squash", "bench/x", cwd=work)
    sh("git", "commit", "-qm", "squash", cwd=work)
    sh("git", "push", "-q", "origin", "main", ":bench/x", cwd=work)
    sh("git", "fetch", "-q", "--prune", cwd=work)
    assert publish.verified_published(run) == (True, "archive on origin/main")


def test_run_missing_from_remotes_is_not_verified(repo):
    work, run = repo
    sh("git", "switch", "-q", "-c", "bench/x", cwd=work)
    publish.execute(publish.plan(run.name), log=lambda m: None)
    # Delete the pushed branch: the archive is still checked out here, but no remote branch holds it.
    sh("git", "push", "-q", "origin", ":bench/x", cwd=work)
    sh("git", "fetch", "-q", "--prune", cwd=work)
    ok, reason = publish.verified_published(run)
    assert not ok and "not on any remote branch" in reason


def test_publish_refuses_private_details(repo, capsys, monkeypatch):
    work, run = repo
    info = json.loads((run / "run.json").read_text())

    def publish_with(**changes):
        (run / "run.json").write_text(json.dumps({**info, **changes}))
        return cli.main(["publish", run.name]), capsys.readouterr().err

    assert publish_with(ollama_url="http://127.0.0.1:11434", env="0.0.0.0:11434", version="0.40.25")[0] == 0
    code, err = publish_with(ollama_url="http://192.0.2.7:11434")
    assert code == 1 and "IP address 192.0.2.7" in err and "non-loopback Ollama URL" in err
    assert "non-loopback Ollama URL" in publish_with(ollama_url="http://ollama.example.org")[1]
    # Made-up addresses in prompts and answers are fine; private strings are not, in any file.
    publish_with()
    results = run / "q8" / "results.jsonl"
    results.write_text('{"answer": "192.168.17.160"}\n')
    assert cli.main(["publish", run.name]) == 0
    capsys.readouterr()
    monkeypatch.setattr(config, "private_strings", lambda: ["Example.org"])
    results.write_text('{"answer": "https://llm.example.ORG"}\n')
    assert cli.main(["publish", run.name]) == 1
    err = capsys.readouterr().err
    assert "private string 1" in err and "example" not in err.casefold()
