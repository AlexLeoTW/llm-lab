"""Picks belong to a host, and reports never mix speeds from two hosts."""

from dataclasses import replace
import json

import pytest

from lab import charts, check, cleanup, cli, config, facts, hosts, model, preflight, registry, report, runs
from lab.model import ConfigError
from lab.paths import ROOT

FLINT = ROOT / "models" / "flint-1.1"


@pytest.fixture
def on(monkeypatch):
    return lambda name: monkeypatch.setattr(config, "host_name", lambda *a: name)


def test_current_host(on):
    on("Hercules")
    assert hosts.current().id == "hercules"
    on("some-laptop")
    assert hosts.current() is None


@pytest.mark.parametrize("name, text, message", [
    ("a.toml", 'name = "B"', "must be named b.toml"),
    ("a.toml", 'name = "A"\nram = 1', "ram"),
    ("a.toml", 'hardware = "x"', "name"),
])
def test_rejects_bad_host_files(tmp_path, monkeypatch, name, text, message):
    (tmp_path / name).write_text(text)
    monkeypatch.setattr(hosts, "DIR", tmp_path)
    with pytest.raises(ConfigError, match=message):
        hosts.load()


def with_serve(host):
    """Flint with its agent pick moved to another host."""
    family = model.load("flint-1.1")
    return replace(family, serve={"agent": replace(family.serve["agent"], host=host)})


def test_check_flags_an_undeclared_host():
    assert check.problems(with_serve("mini")) == []
    assert any("unknown host 'atlas'" in p for p in check.problems(with_serve("atlas")))


def test_cleanup_protects_only_this_hosts_picks(on, fake_ollama):
    from lab.ollama import Ollama
    family = model.load("flint-1.1")
    served = family.serve["agent"].tag.casefold()
    on("Hercules")
    assert served in cleanup.protected_tags(hosts.current())
    on("Mini")
    assert served not in cleanup.protected_tags(hosts.current())
    # Nothing is served here, so cleanup leaves the family's models alone.
    for c in family.candidates.values():
        fake_ollama.add(c.tag)
    plan = cleanup.plan(Ollama(fake_ollama.url), family, [], False)
    assert plan.tags == [] and "no tag yet on Mini" in plan.notes[0]
    on("some-laptop")
    assert served in cleanup.protected_tags(hosts.current())


def test_setup_refuses_another_hosts_pick(on, fake_ollama, capsys):
    on("Mini")
    assert cli.main(["setup", "flint-1.1", "--serve", "agent"]) == 2
    assert "served on hercules, not on this host (mini)" in capsys.readouterr().err


def select(capsys, *argv):
    code = cli.main(["select", "flint-1.1", "q8", "--json", *argv])
    out = capsys.readouterr()
    return json.loads(out.out) if code == 0 else out.err


def test_select_assigns_a_host(on, capsys):
    on("Hercules")
    assert 'host = "hercules"' in select(capsys, "--as", "pi")["toml"]
    assert "--no-install" in select(capsys, "--as", "pi", "--host", "mini", "--num-ctx", "8192")
    plan = select(capsys, "--as", "pi", "--host", "mini", "--num-ctx", "8192", "--no-install")
    assert 'host = "mini"' in plan["toml"]
    assert "no archived run on mini" in plan["warnings"][0]  # Hercules runs are no evidence for Mini
    on("some-laptop")
    assert "pass --host" in select(capsys, "--as", "pi")
    # A replaced pick stays on its host.
    assert 'host = "hercules"' in select(capsys, "--as", "agent", "--replace")["toml"]


def test_registry_has_a_section_per_host(monkeypatch):
    load = model.load
    moved = with_serve("mini")
    monkeypatch.setattr(model, "load", lambda name: moved if name == "flint-1.1" else load(name))
    hercules, mini = registry.render().split("## Mini\n")
    tag = moved.serve["agent"].tag
    assert "## Hercules\n" in hercules and tag not in hercules and tag in mini


def test_preflight_warns_on_an_undeclared_host(on, monkeypatch, fake_ollama):
    from lab import host, trials
    from lab.ollama import Ollama
    monkeypatch.setattr(host, "container", lambda: None)
    family = model.load("flint-1.1")
    suite = family.suite(None)

    def names():
        result = preflight.run(Ollama(fake_ollama.url), family, suite, family.pick(suite.candidates),
                               trials.build(family, suite), preflight.Options(skip_inference=True))
        return [r.status for r in result.results if (r.group, r.target) == ("host", "name")]

    on("Hercules")
    assert names() == []
    on("some-laptop")
    assert names() == ["warn"]


@pytest.fixture
def two_hosts():
    """Flint's screen run, plus the same run as if Mini had measured only q4, at half the speed."""
    archived = [r for r in runs.family_runs(FLINT) if r.suite == "screen"]
    if not archived:
        pytest.skip("Flint archives not checked out (git lfs pull)")
    first = archived[0]
    slow = {}
    for trial_id, record in first.models["q4"].records.items():
        record = json.loads(json.dumps(record))
        if (record.get("response") or {}).get("eval_duration"):
            record["response"]["eval_duration"] *= 2
        slow[trial_id] = record
    second = replace(first, run_id="flint-1.1-screen-20991231T000000Z", info={**first.info, "ollama_hostname": "Mini"},
                     models={"q4": replace(first.models["q4"], records=slow)})
    family = replace(model.load("flint-1.1"), summary_runs=())
    return family, [first, second]


def test_reports_keep_hosts_apart(two_hosts):
    family, both = two_hosts
    alone = facts.compute(family, both[:1])
    f = facts.compute(family, both)
    assert list(f["summary"]) == ["Hercules", "Mini"]
    assert f["summary"]["Hercules"] == alone["summary"]["Hercules"]  # the newer Mini run replaces nothing
    assert f["summary"]["Mini"]["aliases"] == ["q4"]
    context = f["summary"]["Mini"]["contexts"][0]
    speed = {h: s["by_context"][context]["decode_tps"]["values"]["q4"] for h, s in f["summary"].items()}
    assert speed["Mini"] == pytest.approx(speed["Hercules"] / 2, abs=0.02)

    svgs = charts.build(f)
    assert {"decode-hercules.svg", "decode-mini.svg"} <= set(svgs) and "decode.svg" not in svgs
    assert "Decode speed by context size on Mini" in svgs["decode-mini.svg"]
    blocks = report.render_blocks(f, family, list(svgs))
    hercules, mini = blocks["glance"].split("### Mini\n")
    assert "Unsloth Q8" in hercules and "Unsloth Q8" not in mini
    assert all(f"(charts/{name})" in blocks["charts"] for name in svgs)
    assert "on **Mini**, status" in blocks["results"]


def test_a_pick_without_runs_on_its_host_is_a_gap(two_hosts):
    family, both = two_hosts
    pick = {"agent": replace(family.serve["agent"], host="mini")}
    gap = "serve agent: no archived run was recorded on its host, mini"
    assert gap in facts.compute(replace(family, serve=pick), both[:1])["gaps"]
    assert gap not in facts.compute(replace(family, serve=pick), both)["gaps"]


@pytest.mark.parametrize("remote", ["git@github.com:org/llm-lab.git", "https://github.com/org/llm-lab.git",
                                    "https://github.com/org/llm-lab", "ssh://git@github.com/org/llm-lab.git"])
def test_web_url(monkeypatch, remote):
    monkeypatch.setattr(registry.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": remote + "\n"})())
    assert registry.web_url() == "https://github.com/org/llm-lab"


def test_web_url_needs_a_remote(monkeypatch):
    monkeypatch.setattr(registry.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": ""})())
    with pytest.raises(ConfigError, match="origin remote is not set"):
        registry.web_url()


def test_host_page_lists_only_that_hosts_picks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(registry, "web_url", lambda: "https://example.org/lab")
    page = tmp_path / "docs" / "models.md"
    argv = ["registry", "--host", "hercules", "--out", str(page)]
    assert cli.main([*argv, "--check"]) == 1
    assert cli.main(argv) == 0 and cli.main([*argv, "--check"]) == 0
    text = page.read_text()
    summary = json.loads((FLINT / "facts.json").read_text())["summary"]["Hercules"]
    checks = summary["quality_totals"]["q8"]
    row = next(line for line in text.splitlines() if line.startswith("| `flint-1.1:40b-a2b-q8-agent`"))
    assert f"| {checks['passed']}/{checks['planned']} | 28.11 at 256K | 75.77 |" in row
    assert "(https://example.org/lab/blob/main/models/flint-1.1/report.md)" in row and "](../" not in text
    assert "flint" not in registry.render_host(hosts.get("mini"), "x")
    monkeypatch.setattr(registry.model, "picked", lambda host: [])
    assert registry.render_host(hosts.get("mini"), "x").endswith("No served tags yet.\n")
    assert cli.main(["registry", "--host", "hercules"]) == 2
