"""Capture hardware and memory information only on the Ollama host."""

from contextlib import contextmanager
from pathlib import Path
import platform
from threading import Event, Thread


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
