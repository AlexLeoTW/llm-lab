"""Waiting for host RAM between models, and retrying a model that timed out starting."""

import json

import pytest

from lab import cli, host, preflight, runner
from test_bench import Q8, smart_reply

GIB_KIB = 1024**2


class Memory:
    """Available RAM that recovers a few polls after each drop."""

    def __init__(self, baseline_gib=100, lag_polls=3):
        self.baseline = baseline_gib * GIB_KIB
        self.lag = lag_polls
        self.pending = 0
        self.polls = 0

    def drop(self):
        self.pending = self.lag

    def available(self):
        self.polls += 1
        if self.pending:
            self.pending -= 1
            return self.baseline - 40 * GIB_KIB
        return self.baseline


@pytest.fixture
def memory(monkeypatch):
    mem = Memory()
    monkeypatch.setattr(host, "available_kib", mem.available)
    monkeypatch.setattr(host, "sleep", lambda s: None)
    return mem


def test_wait_for_release_waits_until_ram_is_back(memory):
    memory.drop()
    assert host.wait_for_release(memory.baseline) is not None
    assert memory.polls == memory.lag + 1


def test_wait_for_release_gives_up(memory, monkeypatch):
    memory.lag = 10**9
    memory.drop()
    assert host.wait_for_release(memory.baseline, timeout=0) is None


def test_wait_without_baseline_is_free():
    assert host.wait_for_release(None) == 0.0


@pytest.fixture
def two_models(fake_ollama, monkeypatch, tmp_path, memory):
    fake_ollama.add(Q8)
    fake_ollama.add("flint-1.1:40b-a2b-q4_K_M")
    fake_ollama.reply = smart_reply
    monkeypatch.setattr(preflight, "RUNS", tmp_path)
    original = fake_ollama.handle

    def handle(endpoint, payload):
        if endpoint == "generate" and payload and payload.get("keep_alive") == 0:
            memory.drop()  # unloading leaves RAM tied up for a few polls
        return original(endpoint, payload)

    monkeypatch.setattr(fake_ollama, "handle", handle)
    return fake_ollama


def results(capsys, *argv):
    code = cli.main([*argv, "--allow-dirty", "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_preflight_waits_between_models(two_models, memory, capsys):
    code, report = results(capsys, "preflight", "flint-1.1", "long", "--models", "q4", "q8")
    assert code == 0, report
    assert all(m["release_wait_s"] is not None for m in report["models"].values())
    assert memory.polls > 2 * memory.lag  # it actually waited after each unload


def test_preflight_warns_when_ram_never_recovers(two_models, memory, capsys, monkeypatch):
    memory.lag = 10**9
    monkeypatch.setattr(host, "RELEASE_TIMEOUT", 0)
    code, report = results(capsys, "preflight", "flint-1.1", "long", "--models", "q4")
    warnings = [r for r in report["results"] if r["status"] == "warn" and r["group"] == "load"]
    assert code == 0 and "did not recover" in warnings[0]["detail"]


def test_preflight_retries_a_slow_start_once(two_models, capsys):
    failures = {"left": 1}

    def reply(endpoint, payload):
        if payload.get("prompt") == "Reply OK." and failures["left"]:
            failures["left"] -= 1
            return 500, {"error": "timed out waiting for llama-server to start - "}
        return smart_reply(endpoint, payload)

    two_models.reply = reply
    code, report = results(capsys, "preflight", "flint-1.1", "long", "--models", "q8")
    load = next(r for r in report["results"] if r["group"] == "load")
    assert code == 0 and load["status"] == "warn" and "second attempt" in load["detail"]
    assert report["models"]["q8"]["load"]["attempts"] == 2


def test_preflight_fails_after_a_second_slow_start(two_models, capsys):
    two_models.reply = lambda e, p: (500, {"error": "timed out waiting for llama-server to start - "}) \
        if p.get("prompt") == "Reply OK." else smart_reply(e, p)
    code, report = results(capsys, "preflight", "flint-1.1", "long", "--models", "q8")
    load = next(r for r in report["results"] if r["group"] == "load")
    assert code == 1 and "after one retry" in load["detail"]


def test_bench_records_waits(two_models, capsys, tmp_path):
    out = tmp_path / "run"
    code = cli.main(["bench", "flint-1.1", "smoke", "--allow-dirty", "--json", "--out", str(out)])
    capsys.readouterr()
    assert code == 0
    model = json.loads((out / "q8" / "model.json").read_text())
    assert model["release_waits_s"] and all(w is not None for w in model["release_waits_s"])


SLOW_START = (500, {"error": "timed out waiting for llama-server to start - "})


def bench_with_failures(fake, out, capsys, failure, times, suite="smoke"):
    """Run a suite whose requests, once preflight is over, first fail `times` times."""
    failures = {"left": times}

    def reply(endpoint, payload):
        if (out / "q8").exists() and failures["left"]:
            failures["left"] -= 1
            return failure
        return smart_reply(endpoint, payload)

    fake.reply = reply
    code = cli.main(["bench", "flint-1.1", suite, "--models", "q8", "--allow-dirty", "--json", "--out", str(out)])
    capsys.readouterr()
    rows = [json.loads(line) for line in (out / "q8" / "results.jsonl").read_text().splitlines()]
    return code, json.loads((out / "q8" / "model.json").read_text()), rows


def test_bench_retries_a_slow_start_once(two_models, memory, capsys, tmp_path, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(runner, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(host, "sleep", lambda s: clock.update(now=clock["now"] + 900))
    code, model, rows = bench_with_failures(two_models, tmp_path / "run", capsys, SLOW_START, 1)
    assert code == 0 and model["status"] == "complete" and model["request_errors"] == 0
    assert [t["trial_id"] for t in model["load_timeouts"]] == [rows[0]["trial_id"]]
    assert "error" not in rows[0]
    assert clock["now"] > 0  # it waited before the retry, and that time is not counted
    assert all(r["wall_seconds"] == 0 and r.get("warmup_wall_seconds", 0) == 0 for r in rows)


def test_bench_records_an_error_after_a_second_slow_start(two_models, capsys, tmp_path):
    code, model, rows = bench_with_failures(two_models, tmp_path / "run", capsys, SLOW_START, 2)
    assert model["status"] == "partial" and model["request_errors"] == 1
    assert "timed out waiting" in rows[0]["error"] and len(model["load_timeouts"]) == 1


def test_bench_does_not_retry_other_errors(two_models, capsys, tmp_path):
    code, model, rows = bench_with_failures(two_models, tmp_path / "run", capsys, (500, {"error": "boom"}), 1)
    assert model["request_errors"] == 1 and "boom" in rows[0]["error"] and model["load_timeouts"] == []
