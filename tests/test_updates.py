import json

import pytest

from lab import cli, model, pin, quants, updates
from lab.quants import QuantsError

PINNED_REV = "3a53d35c54c9cc25c24d535df4d262e10ab04b33"
Q8 = "32f914d5bc3c8762f4fa4b4c3565042350365db79d51e9e523b6fb509ae6684b"
OTHER = "ab" * 32


def archived(alias):
    (weights,) = pin.archived_weights(model.load("flint-1.1"))[alias]
    return weights


class Upstream:
    """Hugging Face trees per revision, the head of main, and Ollama registry manifests."""

    def __init__(self):
        self.head = PINNED_REV
        self.trees = {PINNED_REV: {"flint-v1.1-Q8_0.gguf": Q8, "README.md": None}}
        self.manifests = {}

    def get_json(self, url, accept="application/json"):
        if "registry.ollama.ai" in url:
            name = url.split("/v2/")[1].replace("/manifests/", ":")
            if name not in self.manifests:
                raise QuantsError(f"{url}: HTTP 404")
            return {"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": d}
                               for d in self.manifests[name]]}
        if url.endswith("/revision/main"):
            return {"sha": self.head}
        rev = (url.split("/tree/")[1] if "/tree/" in url else url.split("/revision/")[1]).split("?")[0]
        rev = self.head if rev == "main" else rev
        if "/revision/" in url:
            return {"sha": rev, "gguf": {}}
        return [{"type": "file", "path": p, **({"lfs": {"oid": oid, "size": 1}} if oid else {"size": 1})}
                for p, oid in self.trees[rev].items()]


@pytest.fixture
def upstream(monkeypatch):
    fake = Upstream()
    # updates calls get_json directly and through quants.list_quants.
    for module in (updates, quants):
        monkeypatch.setattr(module, "get_json", fake.get_json)
    return fake


def check(alias):
    (result,) = updates.run(model.load("flint-1.1"), [alias])
    return result


def test_sources_come_from_setup_scripts():
    family = model.load("flint-1.1")
    assert updates.script_source(family.candidates["q8"]) == (
        "hf_download", ["unsloth/flint-v1.1-GGUF", PINNED_REV, "flint-v1.1-Q8_0.gguf"])
    assert updates.script_source(family.candidates["q4"]) == ("pull", ["flint-1.1:40b-a2b-q4_K_M"])


def test_hf_download_current_while_main_is_the_pin(upstream):
    result = check("q8")
    assert result.status == "current" and "main is the pinned revision" in result.detail


def test_hf_download_ignores_commits_that_leave_the_file(upstream):
    upstream.head = "f" * 40
    upstream.trees[upstream.head] = {"flint-v1.1-Q8_0.gguf": Q8, "README.md": None}
    assert check("q8").status == "current"


def test_hf_download_reports_a_new_file(upstream):
    upstream.head = "f" * 40
    upstream.trees[upstream.head] = {"flint-v1.1-Q8_0.gguf": OTHER}
    result = check("q8")
    assert result.status == "updated" and result.detail == "changed on main: flint-v1.1-Q8_0.gguf"
    assert result.upstream == [f"flint-v1.1-Q8_0.gguf sha256:{OTHER}"]


def test_hf_download_flags_a_pin_that_disagrees_with_its_revision(upstream):
    upstream.trees[PINNED_REV] = {"flint-v1.1-Q8_0.gguf": OTHER}
    result = check("q8")
    assert result.status == "unknown" and "not the pinned weights" in result.detail


def test_resharded_upload_counts_as_updated(upstream):
    upstream.trees["a" * 40] = {f"Q/M-Q-0000{i}-of-00002.gguf": f"{i}" * 64 for i in (1, 2)}
    upstream.trees[upstream.head] = {f"Q/M-Q-0000{i}-of-00003.gguf": f"{i}" * 64 for i in (1, 2, 3)}
    result = updates.Check("x", "t", "")
    updates.check_hf_download(result, "o/M", "a" * 40, "Q/M-Q-*-of-00002.gguf", ())
    assert result.status == "updated" and result.detail == "re-uploaded as 3 file(s); the pinned revision has 2"


def test_hf_pull_compares_the_quant_file_with_archived_weights(upstream):
    (q6,) = archived("q6")
    upstream.trees[PINNED_REV]["flint-v1.1-UD-Q6_K_XL.gguf"] = q6.removeprefix("sha256:")
    assert check("q6").status == "current"
    upstream.trees[PINNED_REV]["flint-v1.1-UD-Q6_K_XL.gguf"] = OTHER
    assert check("q6").status == "updated"


def test_library_pull_compares_registry_layers(upstream):
    upstream.manifests["library/flint-1.1:40b-a2b-q4_K_M"] = list(archived("q4"))
    assert check("q4").status == "current"
    upstream.manifests["library/flint-1.1:40b-a2b-q4_K_M"] = [f"sha256:{OTHER}"]
    result = check("q4")
    assert result.status == "updated" and result.upstream == [f"sha256:{OTHER}"]


def test_unreachable_upstream_is_unknown(upstream):
    result = check("q4")  # no manifest: HTTP 404
    assert result.status == "unknown" and "404" in result.detail


def run(capsys, *argv):
    code = cli.main(list(argv))
    return code, capsys.readouterr().out


def test_cli_defaults_to_served_bases_and_exits_on_change(upstream, capsys):
    code, out = run(capsys, "updates", "flint-1.1", "--json")
    assert code == 0 and [c["alias"] for c in json.loads(out)["checks"]] == ["q8"]
    upstream.head = "f" * 40
    upstream.trees[upstream.head] = {"flint-v1.1-Q8_0.gguf": OTHER}
    code, out = run(capsys, "updates", "flint-1.1")
    assert code == 1 and "updated" in out and "benchmark it against the current one" in out


def test_cli_all_checks_every_candidate(upstream, capsys):
    code, out = run(capsys, "updates", "flint-1.1", "--all", "--json")
    assert code == 1 and len(json.loads(out)["checks"]) == len(model.load("flint-1.1").candidates)
