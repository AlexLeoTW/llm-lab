"""The ported case library must reproduce the prompts in archived legacy runs."""

import json
from pathlib import Path
import tarfile

import pytest

from lab import model, trials
from lab.paths import ROOT

ARCHIVES = sorted(ROOT.glob("**/flint-screen-20261219T012405Z.tar.gz"))


@pytest.mark.skipif(not ARCHIVES, reason="Flint screen archive not checked out (git lfs pull)")
def test_flint_screen_payloads_match_archive():
    with tarfile.open(ARCHIVES[0]) as archive:
        member = next(m for m in archive.getmembers() if m.name.endswith("trials.jsonl"))
        legacy = [json.loads(line) for line in archive.extractfile(member)]
    family = model.load("flint-1.1")
    new = trials.build(family, family.suites["screen"])
    assert len(new) == len(legacy)
    for old, current in zip(legacy, new):
        assert old["kind"] == current["kind"]
        assert old["payload"] == current["payload"], old["id"]
        assert old.get("expected") == current.get("expected"), old["id"]
