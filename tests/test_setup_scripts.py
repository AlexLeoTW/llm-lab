"""Run every setup.sh against stub docker/hf commands and record what they would do."""

import os
from pathlib import Path
import subprocess

import pytest

from lab import model
from lab.paths import ROOT

STUB_DOCKER = """#!/usr/bin/env bash
echo "docker $*" >> "$STUB_LOG"
case "$*" in
  *"ollama show --modelfile"*) echo "FROM /root/.ollama/models/blobs/sha256-weights" ;;
  *"ollama show "*) [[ -n ${STUB_INSTALLED:-} ]] || exit 1 ;;
  *"ollama create"*) cat > "$STUB_LOG.modelfile" ;;
esac
"""


def scripts():
    for name in model.families():
        family = model.load(name)
        for c in family.candidates.values():
            yield pytest.param(c.setup_script, c.tag, id=f"{name}/{c.alias}")
        for s in family.serve.values():
            yield pytest.param(s.setup_script, s.tag, id=f"{name}/serve/{s.name}")


def run_stubbed(tmp_path, script, installed=False):
    (tmp_path / "docker").write_text(STUB_DOCKER)
    (tmp_path / "hf").write_text('#!/usr/bin/env bash\necho "hf $*" >> "$STUB_LOG"\n')
    for stub in ("docker", "hf"):
        (tmp_path / stub).chmod(0o755)
    log = tmp_path / "log"
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "STUB_LOG": str(log)}
    if installed:
        env["STUB_INSTALLED"] = "1"
    subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True)
    return log.read_text() if log.exists() else ""


@pytest.mark.parametrize("script, tag", list(scripts()))
def test_script_installs_its_tag(tmp_path, script, tag):
    log = run_stubbed(tmp_path, script)
    assert f"ollama pull {tag}" in log or f"sh {tag}" in log  # pull or create


def candidate_scripts():
    for name in model.families():
        for c in model.load(name).candidates.values():
            yield pytest.param(c.setup_script, id=f"{name}/{c.alias}")


@pytest.mark.parametrize("script", list(candidate_scripts()))
def test_installed_candidates_are_left_alone(tmp_path, script):
    log = run_stubbed(tmp_path, script, installed=True)
    assert "ollama pull" not in log and "ollama create" not in log and "ollama rm" not in log
    assert "hf download" not in log
