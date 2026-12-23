import json

import pytest

from lab import cli, facts, model, preflight, runs
from lab.paths import ROOT

Q8 = "flint-1.1:unsloth-q8_0"


def smart_reply(endpoint, payload):
    messages = payload.get("messages") or []
    if payload.get("tools"):
        name = payload["tools"][0]["function"]["name"]
        return {"message": {"role": "assistant", "content": "",
                            "tool_calls": [{"function": {"name": name, "arguments": {"path": "README.md"}}}]}}
    if messages and messages[0]["content"] == preflight.SMOKE_JSON:
        return {"message": {"role": "assistant", "content": "[1, 2, 3]"}}
    return None


@pytest.fixture
def ready(fake_ollama, monkeypatch, tmp_path):
    fake_ollama.add(Q8)
    fake_ollama.reply = smart_reply
    monkeypatch.setattr(preflight, "RUNS", tmp_path)
    return fake_ollama


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def by_target(report):
    return {(r["group"], r["target"]): r for r in report["results"]}


def test_preflight_passes_and_loads_at_max_context(ready, capsys):
    code, out, _ = run(capsys, "preflight", "flint-1.1", "smoke", "--allow-dirty", "--json")
    report = json.loads(out)
    assert code == 0, report
    results = by_target(report)
    assert results[("load", "q8")]["status"] == "pass"
    assert results[("smoke", "q8")]["status"] == "pass"
    loads = [p for e, p in ready.requests if e == "generate" and p.get("prompt") == "Reply OK."]
    assert loads[0]["options"]["num_ctx"] == 8192
    assert ready.loaded == []  # unloaded afterwards


def test_preflight_fails_fast_on_missing_model(ready, capsys):
    code, out, _ = run(capsys, "preflight", "flint-1.1", "screen", "--allow-dirty", "--json")
    results = by_target(json.loads(out))
    assert code == 1
    assert "lab setup flint-1.1 q4 --yes" in results[("install", "q4")]["detail"]
    assert not any(e in ("generate", "chat") for e, _ in ready.requests)


def test_preflight_fails_when_server_busy(ready, capsys):
    ready.loaded = [(Q8, 4096)]
    code, out, _ = run(capsys, "preflight", "flint-1.1", "smoke", "--allow-dirty", "--json")
    assert code == 1 and by_target(json.loads(out))[("host", "idle")]["status"] == "fail"


def test_preflight_catches_short_allocation(ready, capsys, monkeypatch):
    original = ready.handle

    def capped(endpoint, payload):
        result = original(endpoint, payload)
        if endpoint == "ps":
            for item in result["models"]:
                item["context_length"] = 4096
        return result

    monkeypatch.setattr(ready, "handle", capped)
    code, out, _ = run(capsys, "preflight", "flint-1.1", "smoke", "--allow-dirty", "--json")
    assert code == 1
    assert "requested 8,192" in by_target(json.loads(out))[("load", "q8")]["detail"]


def test_preflight_catches_broken_template(ready, capsys):
    ready.reply = lambda e, p: {"message": {"role": "assistant", "content": "<|im_start|>garbage"}}
    code, out, _ = run(capsys, "preflight", "flint-1.1", "smoke", "--allow-dirty", "--json")
    smoke = [r["detail"] for r in json.loads(out)["results"] if r["group"] == "smoke"]
    assert code == 1
    assert smoke[0].startswith("answer: malformed") and "renderer" in smoke[0]


def test_bench_writes_a_complete_run(ready, capsys, tmp_path):
    out_dir = tmp_path / "run"
    code, out, err = run(capsys, "bench", "flint-1.1", "smoke", "--allow-dirty", "--json", "--out", str(out_dir))
    assert code == 0, err
    info = json.loads((out_dir / "run.json").read_text())
    assert info["status"] == "complete" and info["schema_version"] == 2
    assert info["models"] == {"q8": Q8}
    assert (out_dir / "preflight.json").exists()
    trials = (out_dir / "trials.jsonl").read_text().splitlines()
    results = (out_dir / "q8" / "results.jsonl").read_text().splitlines()
    assert len(trials) == len(results) == 1 + 6 + 2
    first = json.loads(results[0])
    assert "warmup_response" in first and first["running_model"]["context_length"] == 8192
    model_json = json.loads((out_dir / "q8" / "model.json").read_text())
    assert model_json["status"] == "complete" and model_json["manifest"]["digest"]


def test_bench_does_not_start_when_preflight_fails(ready, capsys, tmp_path):
    code, _, _ = run(capsys, "bench", "flint-1.1", "screen", "--allow-dirty", "--out", str(tmp_path / "x"))
    assert code == 1 and not (tmp_path / "x").exists()


def test_bench_runs_agent_trials_end_to_end(ready, capsys, tmp_path):
    """One search, then an answer: every trial should hold two turns and be graded from the saved run."""
    tag = "muse-glimmer-1.5:ud-iq4-xs"
    ready.add(tag, capabilities=("completion", "tools", "thinking"), renderer="glimmer-1.5", parser="glimmer",
              thinking={"values": ["xhigh"]})

    def agent(endpoint, payload):
        if (payload.get("tools") or [{}])[0].get("function", {}).get("name") != "list_files":
            return smart_reply(endpoint, payload)
        if payload["messages"][-1]["role"] == "tool":
            return {"message": {"role": "assistant", "content": "DONE"}}
        return {"message": {"role": "assistant", "content": "", "thinking": "look first",
                            "tool_calls": [{"function": {"name": "search", "arguments": {"text": "a"}}}]}}

    ready.reply = agent
    out_dir = tmp_path / "run"
    code, out, err = run(capsys, "bench", "muse-glimmer-1.5", "agent-calibration", "--allow-dirty", "--json", "--out", str(out_dir))
    assert code == 0, out + err
    saved = runs.read_directory(out_dir)
    records = saved.models["iq4"].records
    assert len(records) == 18 and all(len(r["turns"]) == 1 for r in records.values())
    second = [p for e, p in ready.requests if e == "chat" and p["messages"][-1]["role"] == "tool"][0]
    assert second["messages"][1]["thinking"] == "look first" and "matches not shown" in second["messages"][2]["content"]
    facts_ = facts.compute(model.load("muse-glimmer-1.5"), [saved])
    row = next(q for q in facts_["quality"] if q["kind"] == "agent")
    assert row["planned"] == 18 and row["passed"] == 0 and row["incorrect"] + row["malformed"] == 18
    assert facts_["speed"][0]["output_tokens"] == 100  # two turns of 50
