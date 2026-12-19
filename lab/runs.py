"""Read archived runs (schema 1 and 2) straight from models/<family>/runs/*.tar.gz."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import tarfile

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
    def schema(self) -> int:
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
    return sorted(runs, key=lambda r: r.started_at)
