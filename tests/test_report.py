import json
from pathlib import Path
import shutil

import pytest

from lab import cli, model, report
from lab.paths import ROOT

ARCHIVES = sorted((ROOT / "benchmark-archives").glob("flint-*.tar.gz")) or \
    sorted((ROOT / "models/flint-1.1/runs").glob("flint-*.tar.gz"))
pytestmark = pytest.mark.skipif(len(ARCHIVES) < 2, reason="Flint archives not checked out (git lfs pull)")

EDITORIAL = """## Decision

Keep Unsloth Q8 for coding agents. It completed `flint-long-20261219T012405Z` at 256K with a 290.96 s median.

## At a glance
"""


@pytest.fixture
def family(tmp_path, monkeypatch):
    root = tmp_path / "models"
    shutil.copytree(ROOT / "models/flint-1.1", root / "flint-1.1",
                    ignore=shutil.ignore_patterns("runs", "charts", "report.md", "facts.json"))
    runs = root / "flint-1.1" / "runs"
    runs.mkdir()
    for archive in ARCHIVES:
        shutil.copy(archive, runs)
    sums = ARCHIVES[0].parent / "SHA256SUMS"
    shutil.copy(sums, runs)
    monkeypatch.setattr(model, "MODELS", root)
    return model.load("flint-1.1", root=root)


def fill(path: Path, decision: str, highlights="- Q4 is fastest at 256K.", limits="- Two trials per context."):
    text = path.read_text()
    for heading, body in (("Decision", decision), ("Highlights", highlights), ("Interpretation and limits", limits)):
        start = text.index(f"## {heading}\n")
        todo_start = text.index("<!-- lab:todo", start)
        todo_end = text.index("-->", todo_start) + 3
        text = text[:todo_start] + body + text[todo_end:]
    path.write_text(text)


def test_report_regenerates_numbers_from_archives(family):
    report.write(report.build(family))
    facts = json.loads((family.path / "facts.json").read_text())
    q8_long = next(r for r in facts["speed"] if r["alias"] == "q8" and r["context"] == 262144)
    assert q8_long["wall_s"] == 290.96 and q8_long["decode_tps"] == 28.11
    assert facts["summary"]["Hercules"]["quality_totals"]["q8"] == {"passed": 7, "planned": 8, "pass_pct": 87.5}
    assert (family.path / "charts" / "tradeoff.svg").exists()
    assert "| Unsloth Q8 |" in (family.path / "report.md").read_text()


def test_reproduce_steps_skip_removed_suites(family):
    toml = family.path / "model.toml"
    toml.write_text(toml.read_text().replace("[suites.long]", "[suites.longer]"))
    report.write(report.build(model.load("flint-1.1", root=family.path.parent)))
    text = (family.path / "report.md").read_text()
    assert "lab bench flint-1.1 screen" in text and "lab bench flint-1.1 long" not in text


def test_regeneration_keeps_editorial_text(family):
    report.write(report.build(family))
    fill(family.path / "report.md", "Keep Q8 (`flint-long-20261219T012405Z`, 290.96 s).")
    before = (family.path / "report.md").read_text()
    # Simulate stale generated text; a rebuild must only touch the generated block.
    stale = before.replace("| Unsloth Q8 |", "| Old Q8 |", 1)
    (family.path / "report.md").write_text(stale)
    report.write(report.build(family))
    assert (family.path / "report.md").read_text() == before


def test_check_passes_when_complete(family):
    report.write(report.build(family))
    fill(family.path / "report.md", "Keep Q8. Median 256K wall time 290.96 s; 7/8 checks (`flint-long-20261219T012405Z`).")
    assert report.check(family) == []
    assert cli.main(["report", "flint-1.1", "--check"]) == 0


def test_check_rejects_unmeasured_numbers_and_unknown_runs(family):
    report.write(report.build(family))
    fill(family.path / "report.md", "Keep Q8: 291.5 s at 256K in `flint-long-20991231T000000Z`.\n\nQ8 is 1.8% slower (derived).")
    problems = report.check(family)
    assert any("'291.5' matches no measured value" in p for p in problems)
    assert any("flint-long-20991231T000000Z" in p for p in problems)
    assert not any("'1.8'" in p for p in problems)  # marked (derived)


def test_check_flags_todo_and_stale_output(family):
    report.write(report.build(family))
    problems = report.check(family)
    assert any("lab:todo" in p for p in problems)
    (family.path / "charts" / "decode.svg").write_text("<svg/>")
    assert any("decode.svg is stale" in p for p in report.check(family))
