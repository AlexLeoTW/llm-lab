"""List the GGUF quantizations a Hugging Face repo offers, with a rough memory fit.

The fit is an estimate for shortlisting only: weights plus a KV cache estimate
from the GGUF's own metadata when Hugging Face exposes it. Preflight's load
check is the real test.
"""

from __future__ import annotations

from collections import defaultdict
import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from . import host

API = "https://huggingface.co/api/models"
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT = re.compile(r"((?:UD-)?(?:I?Q\d+_[A-Z0-9_]+|I?Q\d+|F16|BF16|F32|MXFP4|NVFP4)(?:_[A-Z]+)*)", re.IGNORECASE)


class QuantsError(RuntimeError):
    pass


def get_json(url: str, accept: str = "application/json"):
    query = Request(url, headers={"User-Agent": "lab", "Accept": accept})
    try:
        with urlopen(query, timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        raise QuantsError(f"{url}: HTTP {error.code}") from error
    except (URLError, OSError, ValueError) as error:
        raise QuantsError(f"{url}: {error}") from error


def parse_repo(source: str) -> tuple[str, str | None]:
    source = source.removeprefix("https://huggingface.co/").removeprefix("hf.co/")
    repo, _, quant = source.partition(":")
    if repo.count("/") != 1:
        raise QuantsError("give a Hugging Face repo such as unsloth/flint-v1.1-GGUF (optionally hf.co/ prefixed)")
    return repo, quant or None


def is_drafter(path: str) -> bool:
    """MTP or draft-model weights that ship beside the main GGUFs; not candidates on their own."""
    parts = [part.lower() for part in path.split("/")]
    name = parts[-1]
    return name.startswith(("mtp-", "draft-")) or any(part in ("mtp", "draft", "drafter") for part in parts[:-1])


def list_quants(source: str, revision: str = "main") -> dict:
    repo, _ = parse_repo(source)
    files = get_json(f"{API}/{quote(repo)}/tree/{quote(revision)}?recursive=true")
    # Model info at the requested revision, so the reported sha is the one listed.
    info = get_json(f"{API}/{quote(repo)}/revision/{quote(revision)}?expand[]=gguf&expand[]=sha")
    groups: dict[str, dict] = defaultdict(lambda: {"files": [], "bytes": 0})
    projectors, drafters = [], []
    for item in files:
        path = item.get("path", "")
        if item.get("type") != "file" or not path.lower().endswith(".gguf"):
            continue
        size = (item.get("lfs") or {}).get("size") or item.get("size") or 0
        name = path.rsplit("/", 1)[-1]
        if "mmproj" in name.lower():
            projectors.append({"path": path, "bytes": size})
            continue
        if is_drafter(path):
            drafters.append({"path": path, "bytes": size})
            continue
        key = SHARD.sub(".gguf", path)
        match = QUANT.search(name)
        group = groups[key]
        group["quant"] = match.group(1).upper() if match else name.removesuffix(".gguf")
        group["files"].append(path)
        group["bytes"] += size
    quants = []
    for key, group in sorted(groups.items(), key=lambda kv: kv[1]["bytes"]):
        files_ = sorted(group["files"])
        single = len(files_) == 1 and "/" not in files_[0]
        quants.append({
            "quant": group["quant"], "files": files_, "shards": len(files_),
            "size_gb": round(group["bytes"] / 1e9, 2),
            # Ollama pulls hf.co/<repo>:<quant> for single files at the repo root; split or nested files need hf download.
            "ollama_pull": f"hf.co/{repo}:{group['quant']}" if single else None,
        })
    gguf = info.get("gguf") or {}
    return {"repo": repo, "revision": info.get("sha") or revision, "architecture": gguf.get("architecture"),
            "context_length": gguf.get("context_length"), "total_params": gguf.get("total"),
            "quants": quants, "projectors": projectors, "drafters": drafters}


def add_fit(result: dict, context: int, budget_gib: float | None, kv_bytes_per_token: float | None) -> dict:
    if budget_gib is None:
        memory = host.read_memory()
        budget_gib = memory["ram_total_kib"] / 1024**2 - 8 if memory else None
    kv_gib = kv_bytes_per_token * context / 1024**3 if kv_bytes_per_token else None
    result["fit"] = {"context": context, "budget_gib": round(budget_gib, 1) if budget_gib else None,
                     "kv_cache_gib": round(kv_gib, 1) if kv_gib is not None else None,
                     "kv_basis": "--kv-bytes-per-token" if kv_gib is not None else "unknown; weights only"}
    for q in result["quants"]:
        need = q["size_gb"] * 1e9 / 1024**3 + (kv_gib or 0)
        q["estimated_gib"] = round(need, 1)
        q["fits"] = None if budget_gib is None else need <= budget_gib
    return result
