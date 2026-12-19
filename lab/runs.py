"""Read archived runs (schema 1 and 2) straight from models/<family>/runs/*.tar.gz."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import tarfile
import zipfile

from .paths import ROOT


@dataclass
class ModelRun:
    alias: str
    tag: str
    label: str
    metadata: dict
    records: dict[str, dict]  # trial id -> record

    @property
    def digest(self) -> str | None:
        return (self.metadata.get("manifest") or {}).get("digest")

    @property
    def size_bytes(self) -> int | None:
        return (self.metadata.get("manifest") or {}).get("size")

    @property
    def status(self) -> str:
        return self.metadata.get("status") or ("unfinished" if self.records else "not started")


@dataclass
class Run:
    run_id: str
    family: str
    suite: str
    info: dict
    trials: list[dict]
    models: dict[str, ModelRun]
    archive: Path | None = None
    sha256: str | None = None
    checksum_ok: bool | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return self.info.get("status", "unknown")

    @property
    def schema(self):
        return self.info.get("schema_version", 1)

    @property
    def started_at(self) -> str:
        return self.info.get("started_at", "")

    @property
    def commit(self) -> str | None:
        return (self.info.get("source") or {}).get("git_commit")

    @property
    def ollama_hostname(self) -> str | None:
        return self.info.get("ollama_hostname")

    @property
    def hardware(self) -> dict | None:
        return self.info.get("hardware") or self.info.get("ollama_host_hardware")

    @property
    def image(self) -> str | None:
        container = self.info.get("container")
        if container:
            return f"{container['image']} {container['image_id']}"
        return self.info.get("ollama_image")

    @property
    def server_env(self) -> dict:
        return (self.info.get("container") or {}).get("env") or {}


def trial_context(trial: dict) -> int:
    return trial.get("context") or trial["payload"]["options"]["num_ctx"]


def _jsonl(data: bytes, where: str) -> list[dict]:
    out = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError as error:
                raise ValueError(f"{where}:{number}: {error}") from error
    return out


def read_archive(path: Path, sums: dict[str, str] | None = None) -> Run:
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    files: dict[str, bytes] = {}
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            if member.isfile():
                parts = Path(member.name).parts
                files["/".join(parts[1:])] = tar.extractfile(member).read()
    run = parse(files, str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path))
    run.archive = path
    run.sha256 = digest
    if sums is not None:
        run.checksum_ok = sums.get(path.name) == digest
    return run


GIB = 1024**3
LEGACY_KINDS = {"tool_selection": "tool"}


def read_legacy_zip(path: Path, sums: dict[str, str] | None = None) -> Run:
    """Inkling benchmark revision 2 ZIPs (metadata.json, results.jsonl, summary.csv).

    They predate trials.jsonl: prompts were not archived, and each record holds
    its original grade. Those grades are kept as legacy_outcome rather than re-graded.
    """
    data = path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        base = path.stem
        meta_info = archive.getinfo(f"{base}/metadata.json")
        meta = json.loads(archive.read(meta_info))
        rows = _jsonl(archive.read(f"{base}/results.jsonl"), f"{path.name}/results.jsonl")
    args = meta["args"]
    year, month, day, hour, minute, second = meta_info.date_time
    tags = {t["name"]: t for t in meta.get("tags", [])}
    mapping = meta.get("model_mapping") or {}
    trials: dict[str, dict] = {}
    models: dict[str, ModelRun] = {}
    for row in rows:
        alias = row["model_id"]
        trial_id = f"{row['task']}-r{row['round']}"
        trials.setdefault(trial_id, {
            "id": trial_id, "case": row["task"], "kind": LEGACY_KINDS.get(row["category"], row["category"]),
            "context": row["requested_ctx"], "repeat": row["round"], "expected": row.get("expected"),
            "payload": {"options": {"num_ctx": row["requested_ctx"], "num_predict": args["max_tokens"]}},
            "prompt_archived": False,
        })
        if row["status"] == "ok":
            outcome = "passed" if row["correct"] else "incorrect"
        else:
            outcome = "truncated" if row.get("done_reason") == "length" else "request_error"
        response = {k: row.get(k) for k in ("done_reason", "total_duration", "load_duration", "prompt_eval_count",
                                             "prompt_eval_duration", "prompt_eval_cached_count", "eval_count",
                                             "eval_duration")}
        response["message"] = {"content": row.get("content"), "thinking": row.get("thinking"),
                               "tool_calls": row.get("tool_calls")}
        record = {"trial_id": trial_id, "response": response, "wall_seconds": row.get("wall_s"),
                  "legacy_outcome": outcome, "legacy_parsed": row.get("parsed"),
                  "running_model": {"context_length": row.get("actual_ctx"),
                                    "size": (row.get("reported_size_gib") or 0) * GIB or None,
                                    "size_vram": (row.get("reported_vram_gib") or 0) * GIB or None}}
        if row["status"] != "ok":
            record["error"] = f"legacy status {row['status']} ({row.get('done_reason')})"
        if alias not in models:
            tag = mapping.get(alias) or row["model"]
            models[alias] = ModelRun(alias, tag, alias, {"tag": tag, "manifest": tags.get(tag), "status": "complete"}, {})
        models[alias].records[trial_id] = record
    info = {
        "schema_version": "legacy", "run_id": base, "family": "inkling-2-mini", "suite": f"legacy-{args['suite']}",
        "status": "complete", "started_at": f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}",
        "started_at_basis": "ZIP entry time of metadata.json (time zone unrecorded)",
        "ollama_version": (meta.get("version") or {}).get("version"), "think": args.get("think"),
        "models": {alias: m.tag for alias, m in models.items()},
        "source": {"git_commit": None, "benchmark_revision": meta.get("benchmark_revision")},
        "legacy_args": args,
    }
    run = Run(base, "inkling-2-mini", info["suite"], info, list(trials.values()), models, path,
              sha256(data).hexdigest())
    if sums is not None:
        run.checksum_ok = sums.get(path.name) == run.sha256
    run.notes.append("legacy format: prompts not archived; original per-trial grades kept")
    return run


def read_directory(path: Path) -> Run:
    files = {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    return parse(files, str(path))


def parse(files: dict[str, bytes], where: str) -> Run:
    if "run.json" not in files:
        raise ValueError(f"{where}: no run.json")
    info = json.loads(files["run.json"])
    if info.get("schema_version") not in (1, 2):
        raise ValueError(f"{where}: unsupported run schema {info.get('schema_version')}")
    trials = _jsonl(files.get("trials.jsonl", b""), f"{where}/trials.jsonl")
    labels = info.get("labels") or {}
    models = {}
    for alias, tag in info["models"].items():
        metadata = json.loads(files[f"{alias}/model.json"]) if f"{alias}/model.json" in files else {}
        records = {}
        for record in _jsonl(files.get(f"{alias}/results.jsonl", b""), f"{where}/{alias}/results.jsonl"):
            if record["trial_id"] in records:
                raise ValueError(f"{where}: duplicate result for {alias}/{record['trial_id']}")
            records[record["trial_id"]] = record
        models[alias] = ModelRun(alias, tag, labels.get(alias, alias), metadata, records)
    return Run(
        run_id=info["run_id"],
        family=info.get("family") or info.get("profile"),
        suite=info["suite"],
        info=info,
        trials=trials,
        models=models,
    )


def read_sums(folder: Path) -> dict[str, str]:
    path = folder / "SHA256SUMS"
    sums = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                value, _, name = line.partition("  ")
                sums[name.strip()] = value
    return sums


def family_runs(folder: Path) -> list[Run]:
    """All archived runs of a family, oldest first."""
    runs_dir = folder / "runs"
    if not runs_dir.is_dir():
        return []
    sums = read_sums(runs_dir)
    runs = [read_archive(p, sums) for p in sorted(runs_dir.glob("*.tar.gz"))]
    runs += [read_legacy_zip(p, sums) for p in sorted(runs_dir.glob("*.zip"))]
    return sorted(runs, key=lambda r: r.started_at)
