"""lab.local.toml points the lab at a Compose project outside the repository."""

import os
import platform
import shutil
import subprocess

import pytest

from lab import cleanup, config, host, preflight
from lab.paths import ROOT


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A lab checkout beside a separate Compose project."""
    monkeypatch.setattr(config, "FILE", "lab.local.toml")
    lab, stack = tmp_path / "lab repo", tmp_path / "stack"
    lab.mkdir()
    stack.mkdir()
    (stack / "docker-compose.yaml").write_text("services: {}\n")
    (lab / "lab.local.toml").write_text('host = "Mini"\ncompose_dir = "../stack"\n')
    return lab, stack


def test_defaults_to_the_repository(tmp_path):
    local = config.load(tmp_path)
    assert (local.host, local.compose_dir) == (platform.node(), tmp_path)
    assert local.data_dir == tmp_path / "ollama_data"


def git(*args, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "-c", "protocol.file.allow=always", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def submodule(tmp_path):
    """A repository that holds the lab as a real git submodule. Returns (lab, parent)."""
    source, parent = tmp_path / "source", tmp_path / "host repo"
    for repo in (source, parent):
        git("init", "-q", str(repo), cwd=tmp_path)
    git("commit", "-q", "--allow-empty", "-m", "init", cwd=source)
    git("submodule", "add", "-q", str(source), "lab", cwd=parent)
    return parent / "lab", parent


def test_finds_the_repository_that_holds_the_submodule(submodule):
    lab, parent = submodule
    assert config.load(lab).compose_dir == lab  # the parent runs no Compose project
    (parent / "docker-compose.yml").touch()
    assert config.load(lab).compose_dir == parent


def test_compose_dir_overrides_the_submodule_parent(submodule, monkeypatch):
    lab, parent = submodule
    monkeypatch.setattr(config, "FILE", "lab.local.toml")
    (parent / "compose.yaml").touch()
    (lab / "lab.local.toml").write_text('host = "Mini"\n')
    assert config.load(lab) == config.Local("Mini", parent)
    stack = parent.parent / "stack"
    stack.mkdir()
    (stack / "compose.yaml").touch()
    (lab / "lab.local.toml").write_text('compose_dir = "../../stack"\n')
    assert config.load(lab).compose_dir == stack


def test_setup_scripts_find_the_submodule_parent(submodule):
    lab, parent = submodule
    (parent / "docker-compose.yaml").touch()
    result = lib(lab, parent, "ollama list")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"docker in {parent}: compose exec -T ollama ollama list\n"


def test_reads_host_and_compose_dir(checkout):
    lab, stack = checkout
    assert config.load(lab) == config.Local("Mini", stack)


@pytest.mark.parametrize("text, message", [
    ('compose = "x"', "unknown keys: compose"),
    ("host = 3", "host must be"),
    ('private = "example.org"', "private must be"),
    ('compose_dir = "missing"', "no Compose file"),
    ("host =", "Invalid value"),
])
def test_rejects_bad_settings(checkout, text, message):
    lab, _ = checkout
    (lab / "lab.local.toml").write_text(text)
    with pytest.raises(config.LocalConfigError, match=message):
        config.load(lab)


def test_docker_commands_run_in_the_compose_dir(checkout, monkeypatch):
    lab, stack = checkout
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs.get("cwd")))
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(cleanup, "ROOT", lab)
    local = config.load(lab)
    monkeypatch.setattr(config, "load", lambda *a: local)
    host.container()
    cleanup.execute(cleanup.Plan("x", tags=["x:1"], imports=["imports/x"]), log=lambda m: None)
    assert len(calls) == 3 and {cwd for _, cwd in calls} == {stack}


def test_preflight_records_the_configured_host(monkeypatch, fake_ollama):
    from lab import model, trials
    from lab.ollama import Ollama
    monkeypatch.setattr(config, "host_name", lambda: "Mini")
    monkeypatch.setattr(host, "container", lambda: None)
    family = model.load("flint-1.1")
    suite = family.suite(None)
    report = preflight.run(Ollama(fake_ollama.url), family, suite, family.pick(suite.candidates),
                           trials.build(family, suite), preflight.Options(skip_inference=True))
    assert report.host["ollama_hostname"] == "Mini"


def lib(lab, stack, body):
    """Source the checkout's lib.sh with docker and hf stubbed to print their working directory."""
    (lab / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "lib.sh", lab / "scripts")
    shutil.copytree(ROOT / "lab", lab / "lab", ignore=shutil.ignore_patterns("__pycache__"))
    bin_dir = stack.parent / "bin"
    bin_dir.mkdir()
    for name in ("docker", "hf"):
        (bin_dir / name).write_text(f'#!/bin/sh\necho "{name} in $PWD: $*"\n')
        (bin_dir / name).chmod(0o755)
    return subprocess.run(["bash", "-c", f'source "$1"; {body}', "sh", str(lab / "scripts" / "lib.sh")],
                          env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
                          cwd=stack.parent, capture_output=True, text=True)


def test_setup_scripts_use_the_compose_dir(checkout):
    lab, stack = checkout
    result = lib(lab, stack, "ollama list; hf_download a/b rev '*.gguf' imports/b")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"docker in {stack}: compose exec -T ollama ollama list",
        f"hf in {stack}: download a/b --revision rev --include *.gguf --local-dir ollama_data/imports/b"]


def test_setup_scripts_stop_on_bad_settings(checkout):
    lab, stack = checkout
    (lab / "lab.local.toml").write_text('compose_dir = "missing"\n')
    result = lib(lab, stack, "ollama list")
    assert result.returncode != 0 and result.stdout == ""
    assert "no Compose file" in result.stderr
