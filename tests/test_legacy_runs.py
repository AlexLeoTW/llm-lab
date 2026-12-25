"""The Inkling revision-2 ZIPs read with their original grades and timings."""

from dataclasses import replace

import pytest

from lab import facts, model, runs

FAMILY = model.load("inkling-2-mini")
LEGACY_SUMMARY = ("inkling-32k-no-draft", "inkling-256k-no-draft", "inkling-pi8-32k")
ZIPS = sorted((FAMILY.path / "runs").glob("*.zip"))
pytestmark = pytest.mark.skipif(len(ZIPS) < 7 or ZIPS[0].stat().st_size < 1000,
                                reason="Inkling legacy archives not checked out (git lfs pull)")


def test_legacy_zip_matches_its_checksum_and_keeps_grades():
    sums = runs.read_sums(FAMILY.path / "runs")
    run = runs.read_legacy_zip(FAMILY.path / "runs" / "inkling-32k-no-draft.zip", sums)
    assert run.checksum_ok and run.schema == "legacy"
    assert set(run.models) == {"ud8", "ud4", "iq4"} and len(run.trials) == 72
    outcomes = [r["legacy_outcome"] for r in run.models["iq4"].records.values()]
    assert outcomes.count("passed") == 69 and outcomes.count("truncated") == 2 and outcomes.count("incorrect") == 1


def test_facts_reproduce_the_historical_table():
    # The legacy report's summary runs; model.toml now names newer runs for the pick.
    family = replace(FAMILY, summary_runs=LEGACY_SUMMARY)
    f = facts.compute(family, runs.family_runs(FAMILY.path))
    row = {(r["run_id"], r["alias"]): r for r in f["speed"]}
    assert row[("inkling-32k-no-draft", "ud8")]["decode_tps"] == 19.53
    assert row[("inkling-32k-no-draft", "ud8")]["wall_s"] == 22.41
    assert row[("inkling-iq4-32k-with-draft", "iq4")]["decode_tps"] == 41.39
    assert row[("inkling-iq4-32k-with-draft", "iq4")]["vram_gib"] == 1.4
    # Summary uses only the runs model.toml names, so the mislabeled draft run is out.
    assert f["summary"]["unrecorded"]["runs"] == list(LEGACY_SUMMARY)
    assert f["summary"]["unrecorded"]["quality_totals"]["ud8"] == {"passed": 144, "planned": 144, "pass_pct": 100.0}
    assert any("prompts not archived" in gap for gap in f["gaps"])
