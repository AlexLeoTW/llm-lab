"""Run a suite and save every request and raw response.

Layout of runs/<run-id>/ (schema 2):
  run.json         host, server, source revision and hashes, suite, status
  preflight.json   the checks that passed before inference
  trials.jsonl     exact prompts, options, tools, and expected answers
  <alias>/model.json     tag, digest, /api/show, host memory samples, status
  <alias>/results.jsonl  one raw Ollama response per trial
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import monotonic

from . import grading, host, latency
from .model import Candidate, Family, Suite
from .ollama import Ollama, OllamaError, is_native_judge, think_value
from .paths import ROOT, RUNS
from .preflight import Report, retry_slow_start

SCHEMA_VERSION = 2
WARMUP = "Warm-up only: reply OK."


def write_json(path: Path, data) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def append_jsonl(stream, data) -> None:
    print(json.dumps(data, ensure_ascii=False), file=stream, flush=True)


def source_hashes(family: Family) -> dict:
    files = [p for kind in ("py", "png", "toml", "json") for p in sorted((ROOT / "lab").rglob(f"*.{kind}"))] + [ROOT / "scripts" / "lib.sh"]
    files += sorted(p for folder in family.sources for p in folder.rglob("*")
                    if p.is_file() and not {"runs", "reviews"} & set(p.relative_to(folder).parts)
                    and p.suffix not in (".md", ".svg") and p.name != "facts.json")
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files}


def new_run_dir(family: Family, suite: Suite, started: datetime, out: Path | None) -> Path:
    run_id = f"{family.name}-{suite.name}-{started:%Y%m%dT%H%M%SZ}"
    path = out or RUNS / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def run(api: Ollama, family: Family, suite: Suite, candidates: list[Candidate], trials: list[dict],
        preflight: Report, notes: list[str], out: Path | None = None, log=print) -> tuple[Path, dict]:
    started = datetime.now(timezone.utc)
    directory = new_run_dir(family, suite, started, out)
    think = think_value(suite.think)
    info = {
        "schema_version": SCHEMA_VERSION,
        "grader_version": grading.VERSION,
        "run_id": directory.name,
        "family": family.name,
        "suite": suite.name,
        "suite_description": suite.description,
        "started_at": started.isoformat(),
        "status": "running",
        **preflight.host,
        "runtime_notes": notes,
        "python_version": platform.python_version(),
        "source": {"git_commit": preflight.host.get("git_commit"),
                   "dirty": any(r.target == "git" and r.status != "pass" for r in preflight.results),
                   "sha256": source_hashes(family)},
        "models": {c.alias: c.tag for c in candidates},
        "labels": {c.alias: c.label for c in candidates},
        "think": suite.think,
        "sampling": family.sampling,
        "warmup_prompt": WARMUP if any(t["kind"] == "throughput" for t in trials) else None,
        "timeout_seconds": api.timeout,
    }
    write_json(directory / "run.json", info)
    write_json(directory / "preflight.json", preflight.as_dict())
    with (directory / "trials.jsonl").open("x", encoding="utf-8") as stream:
        for trial in trials:
            append_jsonl(stream, trial)
    log(f"Writing results to {directory}")

    baseline = preflight.host.get("memory_baseline_kib")
    try:
        outcomes = [run_model(api, c, preflight.models[c.alias], trials, think, directory, log, baseline)
                    for c in candidates]
        info["status"] = "complete" if all(outcomes) else "partial"
    except KeyboardInterrupt:
        info["status"] = "interrupted"
        raise
    except (OllamaError, OSError) as error:
        info.update(status="failed", error=str(error))
        raise
    finally:
        info["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(directory / "run.json", info)
    return directory, info


def unload_and_settle(api: Ollama, tag: str, baseline, waits: list) -> None:
    api.unload(tag)
    waits.append(host.wait_for_release(baseline))


def run_model(api: Ollama, c: Candidate, checked: dict, trials: list[dict], think, directory: Path, log,
              baseline=None) -> bool:
    model_dir = directory / c.alias
    model_dir.mkdir()
    metadata = {"tag": c.tag, "label": c.label, "manifest": checked.get("manifest"), "show": checked.get("show"),
                "preflight_load": checked.get("load"), "status": "running"}
    native = is_native_judge(checked.get("show"))
    errors = 0
    waits: list = []  # seconds waited for host RAM after each unload; None = gave up
    timeouts: list = []  # loads that timed out and were retried
    attempted = False
    previous_kind = None

    def timed(send, trial_id=None):
        """Return send() and its wall time, without the time lost to a load that timed out."""
        def attempt():
            started = monotonic()
            return send(), monotonic() - started

        def timed_out(error):
            timeouts.append({"trial_id": trial_id, "error": str(error)})
            print(f"{c.alias} {trial_id or 'first request'}: timed out starting; waiting for host RAM and retrying once",
                  file=sys.stderr, flush=True)

        return retry_slow_start(attempt, api, c.tag, baseline, timed_out)

    try:
        if api.running():
            raise OllamaError("Ollama is no longer idle; another client loaded a model")
        with host.memory_sampler(api.is_local) as memory:
            metadata["host_memory"] = memory
            if trials[0]["kind"] in ("decision", *latency.KINDS):
                # Time the first answer after loading apart, so every trial measures a loaded model.
                log(f"{c.alias}: first request, model not loaded")
                attempted = True
                metadata["first_request"] = first = {}
                first["response"], first["wall_seconds"] = timed(lambda: ask(api, c.tag, trials[0], think, native))
            with (model_dir / "results.jsonl").open("x", encoding="utf-8") as stream:
                for index, trial in enumerate(trials, 1):
                    log(f"{c.alias} [{index}/{len(trials)}] {trial['id']}")
                    record = {"trial_id": trial["id"], "digest": metadata["manifest"]["digest"]}
                    # Throughput trials start from a cold, freshly warmed model.
                    if (trial["kind"] == "throughput" or previous_kind == "throughput") and attempted:
                        unload_and_settle(api, c.tag, baseline, waits)
                        attempted = False
                    try:
                        attempted = True
                        run_trial(api, c.tag, trial, think, record, timed, native)
                    except OllamaError as error:
                        record["error"] = str(error)
                        errors += 1
                        print(f"{c.alias} {trial['id']}: {error}", file=sys.stderr, flush=True)
                    append_jsonl(stream, record)
                    previous_kind = trial["kind"]
        metadata["status"] = "partial" if errors else "complete"
    except OllamaError as error:
        metadata.update(status="failed", error=str(error))
        print(f"{c.alias}: {error}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        raise
    finally:
        try:
            if attempted:
                unload_and_settle(api, c.tag, baseline, waits)
        except OllamaError as error:
            metadata.update(status="failed", cleanup_error=str(error))
        metadata["request_errors"] = errors
        metadata["release_waits_s"] = waits
        metadata["load_timeouts"] = timeouts
        write_json(model_dir / "model.json", metadata)
    return metadata["status"] == "complete"


def ask(api: Ollama, tag: str, trial: dict, think, native: bool) -> dict:
    if trial["kind"] == "decision":
        return api.decide(tag, trial["payload"], native, think=think)
    return api.infer(trial["endpoint"], tag, trial["payload"], think=think)


def run_trial(api: Ollama, tag: str, trial: dict, think, record: dict, timed, native: bool = False) -> None:
    options = trial["payload"]["options"]
    if trial["kind"] == "throughput":
        warmup = {"prompt": WARMUP, "options": {**options, "num_predict": 8}}
        record["warmup_response"], record["warmup_wall_seconds"] = timed(
            lambda: api.infer("generate", tag, warmup, think=think), trial["id"])
    record["response"], record["wall_seconds"] = timed(lambda: ask(api, tag, trial, think, native), trial["id"])
    try:
        record["running_model"] = next((m for m in api.running() if m.get("digest") == record["digest"]), None)
    except OllamaError as error:
        record["telemetry_error"] = str(error)
