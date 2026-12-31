"""Checks that must pass before a suite spends hours on inference.

Four groups, in order:
  host     Ollama reachable and idle, git tree clean, disk space, server settings recorded
  install  every tag present with a digest and the renderer/parser/capabilities in model.toml
  load     each model loads at the suite's largest context with the full window allocated
  smoke    each model returns a trivial JSON answer, and a native tool call when the suite needs one;
           in a decision suite, a reasoning level instead
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import platform
import shutil
import subprocess

from . import config, grading, host, hosts
from .cases import judge
from .model import Candidate, Family, Suite
from .ollama import Ollama, OllamaError, is_native_judge, think_value
from .paths import ROOT, RUNS
from .verify import install_problems, think_problem

SMOKE_JSON = "Return only the JSON array [1, 2, 3]. No prose."
SMOKE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a workspace file by its relative path.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
}
SMOKE_TOOL_PROMPT = "Use the read_file tool to read README.md. Do not answer in prose."
SMOKE_DECISION = "Rename the local variable `count` to `total`."
MIN_FREE_BYTES = 2 * 1024**3


@dataclass
class Result:
    group: str
    target: str
    status: str  # pass | warn | fail
    detail: str
    data: dict = field(default_factory=dict)


@dataclass
class Options:
    allow_dirty: bool = False
    ollama_hostname: str | None = None
    skip_inference: bool = False  # install and host checks only


@dataclass
class Report:
    results: list[Result]
    host: dict
    models: dict  # alias -> {"manifest", "show", "load"}

    @property
    def ok(self) -> bool:
        return not any(r.status == "fail" for r in self.results)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "results": [asdict(r) for r in self.results], "host": self.host,
                "models": self.models}

    def lines(self) -> list[str]:
        marks = {"pass": "ok  ", "warn": "WARN", "fail": "FAIL"}
        return [f"[{marks[r.status]}] {r.group:<7} {r.target:<10} {r.detail}" for r in self.results]


def git(*args) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def run(api: Ollama, family: Family, suite: Suite, candidates: list[Candidate], trials: list[dict],
        options: Options, progress=print) -> Report:
    results: list[Result] = []
    add = lambda *a, **k: results.append(Result(*a, **k))  # noqa: E731
    info: dict = {"runner_hostname": platform.node(), "ollama_url": api.url, "ollama_is_local": api.is_local}

    # --- host ---------------------------------------------------------------
    try:
        info["ollama_version"] = api.version()
        add("host", "ollama", "pass", f"reachable at {api.url}, version {info['ollama_version']}")
        running = api.running()
    except OllamaError as error:
        add("host", "ollama", "fail", f"unreachable: {error}")
        return Report(results, info, {})
    if running:
        names = ", ".join(item.get("name", "?") for item in running)
        add("host", "idle", "fail", f"models already loaded: {names}. Wait or unload them (ollama stop).")
    else:
        add("host", "idle", "pass", "no models loaded")

    # Report outputs and archived runs cannot change what a benchmark sends.
    folders = [str(p.relative_to(ROOT)) for p in family.sources]
    generated = [f":(exclude){folder}/{name}" for folder in folders for name in ("report.md", "facts.json", "charts", "runs", "reviews")]
    dirty = git("status", "--porcelain", "--", "lab", "scripts", *folders, *generated)
    info["git_commit"] = git("rev-parse", "HEAD")
    if dirty is None:
        add("host", "git", "warn", "not a git checkout; the run cannot cite a source revision")
    elif dirty:
        add("host", "git", "warn" if options.allow_dirty else "fail",
            "uncommitted changes in lab/, scripts/, or the model folder"
            + ("" if options.allow_dirty else "; commit them or pass --allow-dirty"),
            {"changes": dirty.splitlines()})
    else:
        add("host", "git", "pass", f"clean at {info['git_commit'][:12]}")

    RUNS.mkdir(exist_ok=True)
    free = shutil.disk_usage(RUNS).free
    add("host", "disk", "pass" if free >= MIN_FREE_BYTES else "fail", f"{free / 1024**3:.1f} GiB free for runs/")

    if api.is_local:
        info["ollama_hostname"] = config.host_name()
        if hosts.current() is None:
            add("host", "name", "warn", f"{info['ollama_hostname']!r} is not declared in hosts/; reports group runs by "
                "this name, so set host in lab.local.toml or add the host")
        info["hardware"] = host.hardware()
        info["container"] = host.container()
        if info["container"]:
            env = info["container"]["env"]
            add("host", "server", "pass", f"{info['container']['image']}; "
                + ", ".join(f"{k}={v}" for k, v in sorted(env.items()) if k.startswith("OLLAMA_")))
        else:
            add("host", "server", "warn", "no running Compose ollama container; image and settings unrecorded")
    else:
        info["ollama_hostname"] = options.ollama_hostname
        add("host", "server", "warn", "remote Ollama: host memory, image, and settings are not recorded"
            + ("" if options.ollama_hostname else "; pass --ollama-hostname"))

    needs_tools = any("tools" in t["payload"] for t in trials)
    # No image smoke test: a build whose image input is broken must still produce a run that shows it.
    needs_vision = any(m.get("images") for t in trials for m in t["payload"].get("messages", []))
    decisions = any(t["kind"] == "decision" for t in trials)
    think = think_value(suite.think)
    per_model = len(trials)
    models_word = "model" if len(candidates) == 1 else "models"
    add("host", "plan", "pass", f"{len(candidates)} {models_word} x {per_model} trials, contexts up to {suite.max_context:,}")

    # --- install ------------------------------------------------------------
    models: dict = {}
    try:
        installed = api.tags()
    except OllamaError as error:
        add("install", "ollama", "fail", str(error))
        return Report(results, info, models)
    for c in candidates:
        problems, details = install_problems(api, c.tag, c.expect, installed, c.weights)
        show = details.get("show") or {}
        if show:
            if (problem := think_problem(show, think)) is not None:
                problems.append(problem)
            if needs_tools and "tools" not in (show.get("capabilities") or []):
                problems.append("the suite sends native tool calls but the model lacks the tools capability")
            if needs_vision and "vision" not in (show.get("capabilities") or []):
                problems.append("the suite sends images but the model lacks the vision capability")
        models[c.alias] = {"tag": c.tag, **details}
        if problems:
            hint = f"; run: lab setup {family.name} {c.alias} --yes" if c.tag.casefold() not in installed or \
                any("renderer" in p or "parser" in p for p in problems) else ""
            if any("not the pinned" in p for p in problems):
                hint += ("; reinstall the pinned build, or add the new weights as a new candidate "
                         "and benchmark them (docs/runbook.md, Pinned weights)")
            add("install", c.alias, "fail", "; ".join(problems) + hint)
        else:
            digest = details["manifest"]["digest"]
            add("install", c.alias, "pass", f"{c.tag} @ {digest[:12]}")
    # Loading takes minutes per model; skip it when the run could not start anyway.
    if options.skip_inference or any(r.status == "fail" for r in results):
        return Report(results, info, models)

    # --- load and smoke -----------------------------------------------------
    output = max(block.output for block in suite.blocks)
    baseline = host.available_kib() if api.is_local else None
    info["memory_baseline_kib"] = baseline
    for c in candidates:
        progress(f"preflight: loading {c.alias} at {suite.max_context:,} tokens")
        sampling = {**family.sampling, "num_ctx": suite.max_context}
        native = decisions and is_native_judge(models[c.alias].get("show"))
        try:
            models[c.alias]["load"] = load_check(api, c, sampling, think, suite.max_context, add, baseline, progress, native)
            if models[c.alias]["load"] is not None and decisions:
                smoke_decision(api, c, sampling, think, output, native, add)
            elif models[c.alias]["load"] is not None:
                smoke(api, c, sampling, think, output, needs_tools, add)
        finally:
            try:
                api.unload(c.tag)
            except OllamaError as error:
                add("load", c.alias, "fail", f"could not unload: {error}")
            settle(baseline, c.alias, add, progress, models[c.alias])
    return Report(results, info, models)


def settle(baseline, alias, add, progress, record: dict) -> None:
    """Give the host its memory back before the next model loads."""
    waited = host.wait_for_release(baseline)
    record["release_wait_s"] = waited
    if waited is None:
        add("load", alias, "warn", f"host RAM did not recover within {host.RELEASE_TIMEOUT}s after unloading; "
            "the next model may start slowly")
    elif waited >= 5:
        progress(f"preflight: waited {waited:.0f}s for host RAM after unloading {alias}")


STARTUP_TIMEOUT = "timed out waiting for llama-server to start"


def retry_slow_start(send, api, tag, baseline, on_timeout):
    """Return send(), retried once if the model timed out starting, after the host has its memory back."""
    try:
        return send()
    except OllamaError as error:
        if STARTUP_TIMEOUT not in str(error):
            raise
        on_timeout(error)
    try:
        api.unload(tag)
    except OllamaError:
        pass
    host.wait_for_release(baseline)
    return send()


def load_check(api, c, sampling, think, context, add, baseline=None, progress=print, native=False) -> dict | None:
    memory_before = host.read_memory() if api.is_local else None
    payload = {"prompt": "Reply OK.", "options": {**sampling, "num_predict": 8}}
    attempts = 1

    def load():
        if native:  # /v1/systemone takes no options, so the server chooses the context
            return api.decide(c.tag, judge.request_payload(SMOKE_DECISION), native)
        return api.infer("generate", c.tag, payload, think=think)

    def timed_out(error):
        nonlocal attempts
        attempts += 1
        progress(f"preflight: {c.alias} timed out starting; waiting for host RAM and retrying once")

    try:
        response = retry_slow_start(load, api, c.tag, baseline, timed_out)
        loaded = next((m for m in api.running() if str(m.get("name") or m.get("model")).casefold()
                       == c.tag.casefold()), None)
    except OllamaError as error:
        add("load", c.alias, "fail", f"could not load at {context:,} tokens: {error}"
            + (" (after one retry)" if attempts > 1 else ""))
        return None
    memory_after = host.read_memory() if api.is_local else None
    data = {"load_seconds": None if native else (response.get("load_duration") or 0) / 1e9, "running": loaded,
            "memory_before": memory_before, "memory_after": memory_after, "attempts": attempts}
    if loaded is None:
        add("load", c.alias, "fail", "the model did not stay loaded after the request", data)
        return data
    allocated = loaded.get("context_length")
    gpu = 100 * loaded["size_vram"] / loaded["size"] if loaded.get("size") else None
    detail = f"{allocated or '?':,} ctx allocated" if allocated else "allocation unreported"
    detail += f", {gpu:.0f}% on GPU" if gpu is not None else ""
    detail += "" if native else f", {data['load_seconds']:.1f}s load"
    if memory_after:
        detail += f", {memory_after['ram_available_kib'] / 1024**2:.1f} GiB RAM left"
    if allocated is not None and allocated < context and not native:
        add("load", c.alias, "fail", detail + f"; requested {context:,}", data)
    elif attempts > 1:
        add("load", c.alias, "warn", detail + "; loaded on the second attempt after a start-up timeout", data)
    elif gpu is not None and gpu < 100:
        add("load", c.alias, "warn", detail + "; partly offloaded to CPU, timings will not be comparable", data)
    else:
        add("load", c.alias, "pass", detail, data)
    return data


def smoke_decision(api, c, sampling, think, output, native, add):
    payload = {**judge.request_payload(SMOKE_DECISION), "options": {**sampling, "num_predict": output}}
    try:
        response = api.decide(c.tag, payload, native, think=think)
    except OllamaError as error:
        add("smoke", c.alias, "fail", f"decision: {error}")
        return
    level = grading.chosen_level({"levels": judge.LEVELS}, response)
    how = "/v1/systemone" if native else "/api/chat"
    if level is None:
        # A model that never names a level is a result, not a broken setup.
        add("smoke", c.alias, "warn", f"decision: no level in its answer through {how}", {"response": response})
    else:
        add("smoke", c.alias, "pass", f"decision: {level} through {how}")


def smoke(api, c, sampling, think, output, needs_tools, add):
    options = {**sampling, "num_predict": output}
    cases = [("answer", {"kind": "coding", "answer_format": "json", "expected": [1, 2, 3]},
              {"messages": [{"role": "user", "content": SMOKE_JSON}], "options": options})]
    if needs_tools:
        cases.append(("tool", {"kind": "tool", "expected": [{"name": "read_file", "arguments": {"path": "README.md"}}]},
                      {"messages": [{"role": "user", "content": SMOKE_TOOL_PROMPT}], "tools": [SMOKE_TOOL],
                       "options": options}))
    for name, trial, payload in cases:
        try:
            record = {"response": api.infer("chat", c.tag, payload, think=think)}
        except OllamaError as error:
            record = {"error": str(error)}
        outcome = grading.grade(trial, record)
        message = (record.get("response") or {}).get("message") or {}
        sample = (message.get("content") or str(message.get("tool_calls") or ""))[:120].replace("\n", " ")
        if outcome == "passed":
            add("smoke", c.alias, "pass", f"{name}: passed")
        else:
            add("smoke", c.alias, "fail", f"{name}: {outcome}; got {sample!r}"
                + ("; check the chat template, renderer, and parser" if outcome in ("misformatted", "malformed", "incorrect") else ""),
                {"record": record})
