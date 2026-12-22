"""Compare each candidate's upstream files with the weights that were benchmarked. Read-only.

The source comes from the candidate's setup.sh:

  hf_download REPO REV INCLUDE DIR  compare the files INCLUDE matches at REV and on main, by SHA-256
  pull hf.co/ORG/REPO:QUANT         compare the quant's file on main with the reference weights
  pull NAME:TAG                     compare the Ollama registry manifest's weight layers with them

The reference weights are the candidate's pin in model.toml, else the single build its
archived runs measured. Nothing is installed or changed; an update is a fact to act on
by benchmarking the new build as its own candidate (docs/runbook.md, Pinned weights).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
import re
import shlex
from urllib.parse import quote

from . import pin
from .model import Candidate, Family
from .quants import API, QuantsError, get_json, list_quants

REGISTRY = "https://registry.ollama.ai/v2"
MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
SHARDS = re.compile(r"-of-\d{5}")
WEIGHT_LAYERS = ("application/vnd.ollama.image.model", "application/vnd.ollama.image.projector")


@dataclass
class Check:
    alias: str
    tag: str
    source: str  # what was compared, e.g. "hf unsloth/X-GGUF@abc123 → main"
    status: str = "unknown"  # current, updated, or unknown
    detail: str = ""
    upstream: list[str] = field(default_factory=list)  # digests or "path sha256:…" upstream now

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def script_source(c: Candidate) -> tuple[str, list[str]] | None:
    """('hf_download', [repo, rev, include]) or ('pull', [tag]) from the candidate's setup.sh."""
    text = c.setup_script.read_text().replace("\\\n", " ")
    for line in text.splitlines():
        words = shlex.split(line, comments=True) if line.strip() else []
        if words[:1] == ["hf_download"] and len(words) >= 4:
            return "hf_download", words[1:4]
        if words[:1] == ["pull"] and len(words) >= 2:
            return "pull", words[1:2]
    return None


def reference(c: Candidate, evidence: dict) -> tuple[str, ...]:
    if c.weights:
        return c.weights
    builds = evidence.get(c.alias, {})
    return next(iter(builds)) if len(builds) == 1 else ()


def tree(repo: str, revision: str) -> dict[str, str]:
    """path -> sha256:<oid> for every LFS file at revision."""
    items = get_json(f"{API}/{quote(repo)}/tree/{quote(revision, safe='')}?recursive=true")
    return {i["path"]: f"sha256:{i['lfs']['oid']}" for i in items if i.get("type") == "file" and i.get("lfs")}


def main_sha(repo: str) -> str:
    return get_json(f"{API}/{quote(repo)}/revision/main").get("sha") or "main"


def check_hf_download(check: Check, repo: str, revision: str, include: str, ref: tuple[str, ...]) -> None:
    head = main_sha(repo)
    check.source = f"hf {repo}@{revision[:12]} → main@{head[:12]}"
    pinned = {p: d for p, d in tree(repo, revision).items() if fnmatch(p, include)}
    if not pinned:
        check.detail = f"no file matches {include!r} at the pinned revision"
        return
    if ref and len(pinned) == 1 and sorted(pinned.values()) != sorted(ref):
        check.detail = "the pinned revision's file is not the pinned weights; fix setup.sh or the pin first"
        return
    if head == revision:
        check.status, check.detail = "current", "main is the pinned revision"
        return
    # Match any shard count on main, so a re-split upload shows up as changed files.
    loose = SHARDS.sub("-of-*", include)
    now = {p: d for p, d in tree(repo, head).items() if fnmatch(p, loose)}
    check.upstream = [f"{p} {d}" for p, d in sorted(now.items())]
    if now == pinned:
        check.status, check.detail = "current", "main moved, but the matched files are unchanged"
    elif not now:
        check.status, check.detail = "updated", f"main no longer has files matching {loose!r}"
    else:
        check.status = "updated"
        if len(now) != len(pinned):
            check.detail = f"re-uploaded as {len(now)} file(s); the pinned revision has {len(pinned)}"
        else:
            names = [p.rsplit("/", 1)[-1] for p in sorted(now) if pinned.get(p) != now[p]]
            check.detail = f"changed on main: {', '.join(names)}"


def check_hf_pull(check: Check, tag: str, ref: tuple[str, ...]) -> None:
    repo, _, quant = tag.removeprefix("hf.co/").partition(":")
    head = main_sha(repo)
    check.source = f"hf {repo}:{quant} on main@{head[:12]}"
    files = tree(repo, head)
    group = next((q for q in list_quants(repo, head)["quants"]
                  if q["quant"].casefold() == quant.casefold() or q["files"] == [quant]), None)
    if group is None or len(group["files"]) != 1:
        check.detail = f"main has no single file for {quant!r}"
        return
    digest = files[group["files"][0]]
    check.upstream = [f"{group['files'][0]} {digest}"]
    if not ref:
        check.detail = "no pinned or archived weights to compare with"
    elif digest in ref:
        check.status, check.detail = "current", "the quant's file on main is the benchmarked weights"
    else:
        check.status, check.detail = "updated", "the quant's file on main differs from the benchmarked weights"


def check_library(check: Check, tag: str, ref: tuple[str, ...]) -> None:
    name, _, version = tag.partition(":")
    name = name if "/" in name else f"library/{name}"
    check.source = f"registry.ollama.ai {name}:{version or 'latest'}"
    manifest = get_json(f"{REGISTRY}/{name}/manifests/{quote(version or 'latest')}", accept=MANIFEST)
    layers = [layer["digest"] for layer in manifest.get("layers", []) if layer.get("mediaType") in WEIGHT_LAYERS]
    check.upstream = layers
    if not ref:
        check.detail = "no pinned or archived weights to compare with"
    elif sorted(layers) == sorted(ref):
        check.status, check.detail = "current", "the registry serves the benchmarked weights"
    else:
        check.status, check.detail = "updated", "the registry serves other weights than were benchmarked"


def run(family: Family, aliases: list[str]) -> list[Check]:
    evidence = pin.archived_weights(family)
    checks = []
    for c in family.pick(aliases):
        check = Check(c.alias, c.tag, source="setup.sh")
        ref = reference(c, evidence)
        found = script_source(c)
        try:
            if found is None:
                check.detail = "setup.sh has no hf_download or pull line"
            elif found[0] == "hf_download":
                check_hf_download(check, *found[1], ref)
            elif found[1][0].startswith("hf.co/"):
                check_hf_pull(check, found[1][0], ref)
            else:
                check_library(check, found[1][0], ref)
        except (QuantsError, KeyError, ValueError) as error:
            check.status, check.detail = "unknown", str(error)
        checks.append(check)
    return checks
