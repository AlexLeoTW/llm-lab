"""Capture hardware and memory information only on the Ollama host."""

from contextlib import contextmanager
import json
from pathlib import Path
import platform
import subprocess
from threading import Event, Thread

from .paths import ROOT


def read_memory():
    source = Path("/proc/meminfo")
    if not source.is_file():
        return None
    fields = {}
    for line in source.read_text(encoding="ascii").splitlines():
        key, value, *_ = line.split()
        if key in {"MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"}:
            fields[key] = int(value)
    if len(fields) != 4:
        return None
    return {
        "ram_total_kib": fields["MemTotal:"],
        "ram_available_kib": fields["MemAvailable:"],
        "swap_total_kib": fields["SwapTotal:"],
        "swap_used_kib": fields["SwapTotal:"] - fields["SwapFree:"],
    }


def hardware():
    cpuinfo = Path("/proc/cpuinfo")
    cpu = None
    if cpuinfo.is_file():
        cpu = next(
            (line.partition(":")[2].strip() for line in cpuinfo.read_text().splitlines()
             if line.startswith("model name")),
            None,
        )
    return {
        "system": platform.system(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu": cpu,
        "memory": read_memory(),
    }


def container() -> dict | None:
    """Image and server settings of the running Compose Ollama service, when local."""
    try:
        cid = subprocess.run(["docker", "compose", "ps", "-q", "ollama"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        if not cid:
            return None
        out = subprocess.run(["docker", "inspect", "--format",
                              "{{json .Config.Image}} {{json .Image}} {{json .Config.Env}}", cid],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        image, image_id, env = (json.loads(part) for part in (out or "").split(" ", 2))
    except ValueError:
        return None
    keep = ("OLLAMA_", "AMD_", "HIP_", "ROCR_", "CUDA_", "GGML_")
    settings = dict(item.split("=", 1) for item in env or [] if item.startswith(keep) and "=" in item)
    return {"image": image, "image_id": image_id, "env": settings}


@contextmanager
def memory_sampler(local):
    baseline = read_memory() if local else None
    if baseline is None:
        yield None
        return
    result = {
        "baseline": baseline,
        "min_ram_available_kib": baseline["ram_available_kib"],
        "peak_swap_used_kib": baseline["swap_used_kib"],
        "interval_seconds": 0.5,
    }
    stop = Event()

    def sample():
        try:
            memory = read_memory()
        except OSError:
            memory = None
        if memory is None:
            result["sampling_incomplete"] = True
            return
        result["min_ram_available_kib"] = min(
            result["min_ram_available_kib"], memory["ram_available_kib"]
        )
        result["peak_swap_used_kib"] = max(
            result["peak_swap_used_kib"], memory["swap_used_kib"]
        )

    def poll():
        while not stop.wait(result["interval_seconds"]):
            sample()

    worker = Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield result
    finally:
        stop.set()
        worker.join()
        sample()
