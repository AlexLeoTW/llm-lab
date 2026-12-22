import io
import json
import shutil
import subprocess

import pytest

from lab import check, cli, model, pin, quants, registry, scaffold, trials
from lab.paths import ROOT


@pytest.fixture
def models(tmp_path, monkeypatch):
    root = tmp_path / "models"
    # Archived runs stay: lab select pins the weights they measured.
    shutil.copytree(ROOT / "models" / "flint-1.1", root / "flint-1.1",
                    ignore=shutil.ignore_patterns("charts", "report.md", "facts.json"))
    # Scaffolded scripts source ../../../../scripts/lib.sh; mirror the repo layout.
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    for module in (model, cli):
        monkeypatch.setattr(module, "MODELS", root)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "PATH", tmp_path / "docs" / "models.md")
    return root


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


NEW = ["new", "gemma-5", "--summary", "Gemma 5 for agents", "--candidate", "q4=gemma5:27b-q4_K_M",
       "--candidate", "ud8=hf.co/unsloth/gemma-5-GGUF:UD-Q8_K_XL", "--label", "ud8=Unsloth UD-Q8",
       "--think", "high"]


def test_new_is_a_dry_run(models, capsys):
    code, out, _ = run(capsys, *NEW, "--json")
    files = json.loads(out)["files"]
    assert code == 0 and not (models / "gemma-5").exists()
    assert files["candidates/q4/setup.sh"].endswith("pull gemma5:27b-q4_K_M\n")


def test_new_writes_a_valid_family(models, capsys):
    code, out, err = run(capsys, *NEW, "--yes")
    assert code == 0, out + err
    family = model.load("gemma-5")
    assert check.problems(family) == []
    assert family.candidates["ud8"].label == "Unsloth UD-Q8"
    assert family.candidates["ud8"].expect.capabilities == ("completion", "tools", "thinking")
    for suite in family.suites.values():
        assert trials.build(family, suite)
    assert run(capsys, *NEW, "--yes")[0] == 2  # refuses to overwrite


def test_new_with_renderer_rebuilds_hf_candidates(models, capsys):
    code, _, _ = run(capsys, *NEW, "--renderer", "gemma5", "--parser", "gemma5", "--yes")
    family = model.load("gemma-5")
    assert family.candidates["ud8"].tag == "gemma-5-bench:ud8"
    assert family.candidates["q4"].tag == "gemma5:27b-q4_K_M"  # library tags already carry their template
    assert "RENDERER gemma5" in (models / "gemma-5/candidates/ud8/Modelfile").read_text()
    assert check.problems(family) == []


def test_new_without_tools_skips_tool_cases(models, capsys):
    run(capsys, *NEW, "--no-tools", "--yes")
    family = model.load("gemma-5")
    built = [t for s in family.suites.values() for t in trials.build(family, s)]
    assert not any("tools" in t["payload"] for t in built)


Q6 = "hf.co/unsloth/flint-v1.1-GGUF:UD-Q6_K_XL"


def archived_q6() -> tuple[str, ...]:
    return pin.archived_weights(model.load("flint-1.1")).get("q6", {}).popitem()[0]


def test_select_writes_serve_files_and_registry(models, capsys, fake_ollama, monkeypatch):
    weights = archived_q6()
    fake_ollama.add(Q6, weights=weights)
    (models / "flint-1.1" / "facts.json").write_text(json.dumps({"speed": [
        {"alias": "q6", "context": 131072, "responses": 2, "planned": 2},
        {"alias": "q6", "context": 262144, "responses": 2, "planned": 2}]}))
    code, out, _ = run(capsys, "select", "flint-1.1", "q6", "--as", "pi", "--param", "temperature=1.0", "--json")
    plan = json.loads(out)
    assert code == 0 and plan["dry_run"] and plan["tag"] == "flint-1.1:q6-pi"
    assert "PARAMETER num_ctx 262144" in plan["files"]["Modelfile"]
    assert plan["pin"]["weights"] == list(weights) and plan["pin"]["changes"]

    def fake_run(command, **kwargs):
        fake_ollama.derive("flint-1.1:q6-pi", Q6)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    code, out, err = run(capsys, "select", "flint-1.1", "q6", "--as", "pi", "--param", "temperature=1.0",
                         "--use", "Pi harness", "--yes")
    assert code == 0, out + err
    family = model.load("flint-1.1")
    assert set(family.serve) == {"agent", "pi"}
    assert family.candidates["q6"].weights == weights
    assert check.problems(family) == []
    text = registry.PATH.read_text()
    assert "`flint-1.1:q6-pi` | Pi harness" in text and "flint-1.1:40b-a2b-q8-agent" in text


def test_select_replace_keeps_the_served_tag_use_and_parameters(models, capsys, fake_ollama, monkeypatch):
    weights = next(iter(pin.archived_weights(model.load("flint-1.1"))["q6"]))
    fake_ollama.add("hf.co/unsloth/flint-v1.1-GGUF:UD-Q6_K_XL", weights=weights)
    before = scaffold.modelfile_params((models / "flint-1.1/serve/agent/Modelfile").read_text())
    argv = ["select", "flint-1.1", "q6", "--as", "agent", "--replace", "--param", "temperature=0.7"]

    # No facts.json here, so no archived run vouches for the kept 262,144-token context.
    code, out, _ = run(capsys, *argv, "--json")
    plan = json.loads(out)
    assert code == 0 and plan["warnings"] and "262,144 tokens" in plan["warnings"][0]

    def fake_run(command, **kwargs):
        fake_ollama.derive("flint-1.1:40b-a2b-q8-agent", "hf.co/unsloth/flint-v1.1-GGUF:UD-Q6_K_XL")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    code, out, err = run(capsys, *argv, "--yes")
    assert code == 0, out + err
    serve = model.load("flint-1.1").serve["agent"]
    assert serve.candidate == "q6" and serve.tag == "flint-1.1:40b-a2b-q8-agent"
    assert serve.use == "Coding agents on Hercules (262,144-token context)"
    after = scaffold.modelfile_params((serve.path / "Modelfile").read_text())
    assert after == [(k, "0.7" if k == "temperature" else v) for k, v in before]
    assert ("num_ctx", "262144") in after and ("repeat_penalty", "1.0") in after


def test_serve_params_override_in_place():
    current = [("num_ctx", "8192"), ("stop", "<a>"), ("stop", "<b>"), ("top_k", "20")]
    assert scaffold.serve_params(current, {"top_k": "40", "seed": "1"}) == [
        ("num_ctx", "8192"), ("stop", "<a>"), ("stop", "<b>"), ("top_k", "40"), ("seed", "1")]
    assert scaffold.serve_params(current, {"stop": "<c>"}) == [("num_ctx", "8192"), ("stop", "<c>"), ("top_k", "20")]


def test_select_needs_a_context(models, capsys):
    code, _, err = run(capsys, "select", "flint-1.1", "q4", "--as", "pi")
    assert code == 2 and "--num-ctx" in err


def test_quants_groups_shards_and_estimates_fit(monkeypatch, capsys):
    tree = [
        {"type": "file", "path": "Model-Q4_K_M.gguf", "lfs": {"size": 20 * 10**9}},
        {"type": "file", "path": "UD-Q8_K_XL/Model-UD-Q8_K_XL-00001-of-00002.gguf", "lfs": {"size": 30 * 10**9}},
        {"type": "file", "path": "UD-Q8_K_XL/Model-UD-Q8_K_XL-00002-of-00002.gguf", "lfs": {"size": 30 * 10**9}},
        {"type": "file", "path": "mmproj-F16.gguf", "lfs": {"size": 10**9}},
        {"type": "file", "path": "MTP/mtp-Model-Q8_0.gguf", "lfs": {"size": 4 * 10**9}},
        {"type": "file", "path": "MTP/mtp-Model-shared-Q4_K_M.gguf", "lfs": {"size": 2 * 10**9}},
        {"type": "file", "path": "README.md", "size": 100},
    ]
    info = {"sha": "abc123def4567890", "gguf": {"architecture": "gemma5", "context_length": 262144}}

    urls = []

    def fake_urlopen(request, timeout):
        urls.append(request.full_url)
        return io.BytesIO(json.dumps(tree if "/tree/" in request.full_url else info).encode())

    monkeypatch.setattr(quants, "urlopen", fake_urlopen)
    code, out, _ = run(capsys, "quants", "hf.co/org/Model-GGUF", "--revision", "abc123", "--budget-gib", "50", "--json")
    result = json.loads(out)
    by_quant = {q["quant"]: q for q in result["quants"]}
    assert code == 0
    assert by_quant["Q4_K_M"]["ollama_pull"] == "hf.co/org/Model-GGUF:Q4_K_M" and by_quant["Q4_K_M"]["fits"]
    assert by_quant["UD-Q8_K_XL"]["shards"] == 2 and by_quant["UD-Q8_K_XL"]["size_gb"] == 60.0
    assert by_quant["UD-Q8_K_XL"]["ollama_pull"] is None and by_quant["UD-Q8_K_XL"]["fits"] is False
    assert result["projectors"][0]["path"] == "mmproj-F16.gguf"
    # Drafters are listed apart, and both requests use the pinned revision.
    assert set(by_quant) == {"Q4_K_M", "UD-Q8_K_XL"}
    assert [d["path"] for d in result["drafters"]] == ["MTP/mtp-Model-Q8_0.gguf", "MTP/mtp-Model-shared-Q4_K_M.gguf"]
    assert all("abc123" in url for url in urls) and any("/revision/abc123" in url for url in urls)
