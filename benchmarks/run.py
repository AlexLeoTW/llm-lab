#!/usr/bin/env python3
"""Run a versioned benchmark suite against a direct Ollama endpoint."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

import flint
from grading import VERSION as GRADER_VERSION
from host import hardware, memory_sampler
from profiles import ROOT, load_profile, select_models


SCHEMA_VERSION = 1
WARMUP = "Warm-up only: reply OK."
WORKLOADS = {"flint": flint}


class OllamaError(RuntimeError):
    pass


def request(url, timeout, endpoint, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    query = Request(f"{url}/api/{endpoint}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(query, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        with error:
            details = error.read(4096).decode(errors="replace")
        raise OllamaError(f"/api/{endpoint}: HTTP {error.code}: {details}") from error
    except (OSError, URLError, HTTPException, ValueError) as error:
        raise OllamaError(f"/api/{endpoint}: {error}") from error
    if not isinstance(result, dict):
        raise OllamaError(f"/api/{endpoint}: expected a JSON object")
    if result.get("error"):
        raise OllamaError(f"/api/{endpoint}: {result['error']}")
    return result


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def append_jsonl(stream, data):
    print(json.dumps(data, ensure_ascii=False), file=stream, flush=True)


def build_trials(profile, suite):
    workload = WORKLOADS[profile["workload"]]
    for context in suite["contexts"]:
        for repeat in range(1, suite["repeats"] + 1):
            yield {
                "id": f"throughput-{context}-{repeat}",
                "kind": "throughput",
                "repeat": repeat,
                "endpoint": "generate",
                "payload": {
                    "prompt": workload.speed_prompt(context, repeat, suite["chars_per_context_token"]),
                    "options": {**profile["sampling"], "num_ctx": context, "num_predict": suite["output"]},
                },
            }
    if not suite["quality"]:
        return
    quality = profile["quality"]
    options = {**profile["sampling"], "num_ctx": quality["context"], "num_predict": quality["output"]}
    for name, question, expected in workload.QUESTIONS:
        yield {
            "id": name,
            "kind": "coding",
            "endpoint": "generate",
            "payload": {
                "prompt": question + '\nReturn only a JSON object with one key "answer" containing the answer. No markdown or explanation.',
                "options": options,
            },
            "expected": expected,
        }
    for name, question, tool, arguments in workload.TOOL_CASES:
        yield {
            "id": name,
            "kind": "tool",
            "endpoint": "chat",
            "payload": {
                "messages": [{"role": "user", "content": question}],
                "tools": workload.TOOLS,
                "options": options,
            },
            "expected": [{"name": tool, "arguments": arguments}],
        }


def git_output(*args):
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def source_metadata(profile_name):
    source_files = sorted((ROOT / "benchmarks").glob("*.py"))
    source_files.append(ROOT / "benchmarks" / "profiles" / f"{profile_name}.json")
    changed = git_output("status", "--porcelain", "--", "benchmarks")
    return {
        "git_commit": git_output("rev-parse", "HEAD"),
        "benchmark_files_dirty": bool(changed) if changed is not None else None,
        "sha256": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in source_files},
    }


def run_info(args, models, started, out):
    hostname = platform.node()
    return {
        "schema_version": SCHEMA_VERSION,
        "grader_version": GRADER_VERSION,
        "run_id": out.name,
        "started_at": started.isoformat(),
        "status": "running",
        "runner_hostname": hostname,
        "ollama_hostname": hostname if args.local_ollama else args.ollama_hostname,
        "ollama_host_is_local": args.local_ollama,
        "ollama_host_hardware": hardware() if args.local_ollama else None,
        "ollama_image": args.ollama_image,
        "runtime_notes": args.runtime_note,
        "python_version": platform.python_version(),
        "source": source_metadata(args.profile),
        "profile": args.profile,
        "suite": args.suite,
        "models": models,
        "think": args.think,
        "warmup_prompt": WARMUP,
        "timeout_seconds": args.timeout,
        "ollama_url": args.url,
    }


def running_models(api):
    return api("ps")["models"]


def require_idle(api):
    models = running_models(api)
    if models:
        names = ", ".join(item.get("name", "(unknown)") for item in models)
        raise OllamaError(f"Ollama must be idle before a benchmark. Loaded models: {names}")


def unload(api, model):
    api("generate", {"model": model, "keep_alive": 0, "stream": False})
    deadline = monotonic() + 30
    while any(
        str(item.get("name") or item.get("model")).casefold() == model.casefold()
        for item in running_models(api)
    ):
        if monotonic() >= deadline:
            raise OllamaError(f"{model} is still loaded after unloading")
        sleep(0.5)


def infer(api, endpoint, model, think, payload):
    request_body = {**payload, "model": model, "stream": False, "keep_alive": "10m"}
    if think != "auto":
        request_body["think"] = {"on": True, "off": False}.get(think, think)
    response = api(endpoint, request_body)
    field, expected_type = ("message", dict) if endpoint == "chat" else ("response", str)
    if response.get("done") is not True or not isinstance(response.get(field), expected_type):
        raise OllamaError(f"/api/{endpoint}: expected a completed response with {field}")
    return response


def run_trial(api, model, trial, think, record):
    options = trial["payload"]["options"]
    if trial["kind"] == "throughput":
        warmup_started = monotonic()
        record["warmup_response"] = infer(
            api, "generate", model, think,
            {"prompt": WARMUP, "options": {**options, "num_predict": 8}},
        )
        record["warmup_wall_seconds"] = monotonic() - warmup_started
    started = monotonic()
    record["response"] = infer(api, trial["endpoint"], model, think, trial["payload"])
    record["wall_seconds"] = monotonic() - started
    try:
        record["running_model"] = next(
            (item for item in running_models(api) if item.get("digest") == record["digest"]), None,
        )
    except OllamaError as error:
        record["telemetry_error"] = str(error)


def run_model(api, alias, model, manifest, trials, args, out):
    model_dir = out / alias
    model_dir.mkdir()
    metadata = {"tag": model, "manifest": manifest, "status": "running"}
    attempted = False
    previous_kind = None
    error_count = 0
    try:
        if manifest is None:
            raise OllamaError(f"{model} is missing. Run setup_candidates.sh to install it.")
        if manifest.get("remote_model") or manifest.get("remote_host") or not manifest.get("digest"):
            raise OllamaError(f"{model} must be a local model with a known digest")
        require_idle(api)
        metadata["show"] = api("show", {"model": model})
        with memory_sampler(args.local_ollama) as memory:
            metadata["host_memory"] = memory
            with (model_dir / "results.jsonl").open("x", encoding="utf-8") as stream:
                for trial in trials:
                    print(f"{alias} {trial['id']}", flush=True)
                    record = {"trial_id": trial["id"], "digest": manifest["digest"]}
                    if trial["kind"] == "throughput" or previous_kind == "throughput":
                        if attempted:
                            unload(api, model)
                            attempted = False
                        require_idle(api)
                    try:
                        attempted = True
                        run_trial(api, model, trial, args.think, record)
                    except (OllamaError, OSError) as error:
                        record["error"] = str(error)
                        error_count += 1
                        print(f"{alias} {trial['id']}: {error}", file=sys.stderr, flush=True)
                    append_jsonl(stream, record)
                    previous_kind = trial["kind"]
        metadata["status"] = "partial" if error_count else "complete"
    except OllamaError as error:
        metadata.update(status="failed", error=str(error))
        print(f"{alias}: {error}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        raise
    except (OSError, KeyError) as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        try:
            if attempted:
                unload(api, model)
        except OllamaError as error:
            metadata.update(status="failed", cleanup_error=str(error))
            raise
        finally:
            metadata["request_errors"] = error_count
            write_json(model_dir / "model.json", metadata)
    return metadata["status"] == "complete"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("--suite", default="screen")
    parser.add_argument("--models", nargs="+", metavar="ALIAS")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--think", default="auto", help="auto, on, off, or a model-supported thinking level")
    parser.add_argument("--timeout", type=float, default=7200, help="inference socket timeout in seconds")
    parser.add_argument("--out", type=Path, help="new directory for raw run output")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--local-ollama", action="store_true", help="assert Ollama runs on this machine")
    placement.add_argument("--ollama-hostname", help="hostname of the remote Ollama machine, when known")
    parser.add_argument("--ollama-image", help="Ollama image tag and image ID, when known")
    parser.add_argument("--runtime-note", action="append", default=[], help="record a server configuration detail")
    args = parser.parse_args()
    url = urlsplit(args.url)
    if url.scheme not in ("http", "https") or not url.hostname or any(
        (url.username, url.password, url.query, url.fragment, url.path.rstrip("/"))
    ):
        parser.error("--url must be a direct HTTP(S) Ollama origin without credentials or a path")
    if args.local_ollama and url.hostname not in ("127.0.0.1", "::1", "localhost"):
        parser.error("--local-ollama requires a loopback URL")
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be positive and finite")
    args.url = args.url.rstrip("/")
    return parser, args


def main():
    parser, args = parse_args()
    try:
        profile = load_profile(args.profile)
        if args.suite not in profile["suites"]:
            raise ValueError(f"Choose one of these suites: {', '.join(profile['suites'])}")
        suite = profile["suites"][args.suite]
        models = select_models(profile, args.models or suite["models"])
        trials = list(build_trials(profile, suite))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{args.profile}-{args.suite}-{uuid4().hex[:8]}"
    out = args.out or ROOT / "benchmark-runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    info = run_info(args, models, started, out)
    write_json(out / "run.json", info)
    print(f"Writing results to {out.resolve()}", flush=True)
    with (out / "trials.jsonl").open("x", encoding="utf-8") as stream:
        for trial in trials:
            append_jsonl(stream, trial)

    # Use a short socket timeout for inspection and cleanup calls.
    def api(endpoint, payload=None):
        inference = endpoint in {"chat", "generate"} and payload.get("keep_alive") != 0
        return request(args.url, args.timeout if inference else 10, endpoint, payload)

    try:
        info["ollama_version"] = api("version")["version"]
        require_idle(api)
        manifests = {item["name"].casefold(): item for item in api("tags")["models"]}
        write_json(out / "run.json", info)
        complete = []
        for alias, tag in models.items():
            complete.append(run_model(api, alias, tag, manifests.get(tag.casefold()), trials, args, out))
        info["status"] = "complete" if all(complete) else "partial"
    except (OllamaError, OSError, KeyError) as error:
        info.update(status="failed", error=str(error))
        raise
    except KeyboardInterrupt:
        info["status"] = "interrupted"
        raise
    finally:
        info["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(out / "run.json", info)
    return 0 if info["status"] == "complete" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OllamaError, OSError, KeyError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Interrupted. Results collected so far are in the run directory.", file=sys.stderr)
        sys.exit(130)
