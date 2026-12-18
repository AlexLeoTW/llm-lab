#!/usr/bin/env python3
"""Generate Markdown tables from saved benchmark runs without contacting Ollama."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

from grading import VERSION, grade


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error


def metric_median(values, suffix=""):
    values = [value for value in values if value is not None]
    return f"{median(values):,.2f}{suffix}" if values else "—"


def measured_range(values):
    values = sorted({value for value in values if value is not None})
    if len(values) < 2:
        return f"{values[0]:,}" if values else "—"
    return f"{values[0]:,}–{values[-1]:,}"


def rate(tokens, duration_ns):
    return tokens * 1e9 / duration_ns if tokens is not None and duration_ns else None


def prefill(response):
    tokens = response.get("prompt_eval_count")
    cached = response.get("prompt_eval_cached_count")
    if tokens is not None and cached is not None:
        tokens = max(0, tokens - cached)
    return rate(tokens, response.get("prompt_eval_duration"))


def safe_cell(value):
    return str(value).replace("|", r"\|").replace("\n", " ").replace("\r", " ")


def row(*cells):
    return "| " + " | ".join(safe_cell(cell) for cell in cells) + " |"


def table(*headers):
    return [row(*headers), row(*["---"] * len(headers))]


def valid_responses(records):
    return [record for record in records if "response" in record and "error" not in record]


def performance_row(alias, group, records):
    trial = group[0]
    kind = trial["kind"]
    options = trial["payload"]["options"]
    context, output = options["num_ctx"], options["num_predict"]
    throughput = kind == "throughput"
    successes = valid_responses(records)
    responses = [record["response"] for record in successes]
    allocations = [record.get("running_model") or {} for record in successes]
    potential_truncations = sum(
        response["prompt_eval_count"] + output >=
        (allocation.get("context_length") or context) - 64
        for response, allocation in zip(responses, allocations)
        if response.get("prompt_eval_count") is not None
    )
    shorter_outputs = sum(
        response["eval_count"] < output * 0.8
        for response in responses if response.get("eval_count") is not None
    )
    gpu = [
        100 * item["size_vram"] / item["size"]
        for item in allocations if item.get("size") and item.get("size_vram") is not None
    ]
    flags = [f"{potential_truncations} near context limit"]
    if throughput:
        flags.append(f"{shorter_outputs} short output")
    label = [alias] if throughput else [alias, kind]
    load_field = "warmup_response" if throughput else "response"
    return row(
        *label, f"{context:,}", measured_range(item.get("context_length") for item in allocations),
        f"{len(successes)}/{len(group)}",
        measured_range(item.get("prompt_eval_count") for item in responses),
        measured_range(item.get("eval_count") for item in responses),
        metric_median(prefill(item) for item in responses),
        metric_median(rate(item.get("eval_count"), item.get("eval_duration")) for item in responses),
        metric_median(
            response["load_duration"] / 1e9
            for record in successes if (response := record.get(load_field, {})).get("load_duration") is not None
        ),
        metric_median(record.get("wall_seconds") for record in successes),
        metric_median(gpu, "%"),
        ", ".join(flags) if successes else "—",
    )


def quality_row(alias, kind, trials, records, issues):
    judgments = Counter()
    correct_seconds = []
    for trial in trials:
        record = records.get(trial["id"])
        outcome = grade(trial, record) if record else "missing"
        judgments[outcome] += 1
        if outcome == "passed":
            correct_seconds.append(record.get("wall_seconds"))
        else:
            issues.append(row(alias, trial["id"], outcome))
    return row(
        alias, kind, f"{judgments['passed']}/{len(trials)}", judgments["incorrect"], judgments["malformed"],
        judgments["truncated"], judgments["request_error"], judgments["missing"], metric_median(correct_seconds),
    )


def gib(kib):
    return f"{kib / 1024**2:.2f}" if kib is not None else "—"


def summarize(directory):
    info = read_json(directory / "run.json")
    if info["schema_version"] != 1:
        raise ValueError(f"Unsupported run schema {info['schema_version']} in {directory}")
    trials_file = directory / "trials.jsonl"
    if not trials_file.exists():
        raise ValueError(f"No trial definitions in {directory}")
    trials = list(read_jsonl(trials_file))
    performance = {}
    quality = {}
    for trial in trials:
        kind = trial["kind"]
        options = trial["payload"]["options"]
        performance.setdefault((kind, options["num_ctx"], options["num_predict"]), []).append(trial)
        if "expected" in trial:
            quality.setdefault(kind, []).append(trial)
    lines = [
        f"## {info['profile']} / {info['suite']} / {info['run_id']}", "",
        f"- Run status `{info['status']}`",
        f"- Runner host `{info['runner_hostname']}`",
        f"- Ollama host `{info.get('ollama_hostname') or 'unrecorded'}`",
        f"- Ollama version `{info.get('ollama_version') or 'unrecorded'}`",
        f"- Ollama image `{info.get('ollama_image') or 'unrecorded'}`",
        f"- Started `{info['started_at']}`",
        f"- Source commit `{info['source'].get('git_commit') or 'unrecorded'}`",
        f"- Grader version `{VERSION}`",
    ]
    for note in info.get("runtime_notes", []):
        lines.append(f"- Server setting {note}")
    if info.get("error"):
        lines.append(f"- Run error {info['error']}")
    model_rows = table("Alias", "Tag", "Ollama digest", "Status", "Minimum host RAM available (GiB)", "Peak host swap used (GiB)")
    performance_columns = (
        "Requested ctx", "Allocated ctx", "Responses / planned", "Input tokens", "Output tokens",
        "Median prefill t/s", "Median decode t/s", "Median load (s)", "Median wall (s)", "Median GPU allocation", "Flags",
    )
    throughput_rows = []
    scored_performance_rows = []
    quality_rows = table(
        "Model", "Check", "Passed / planned", "Incorrect", "Malformed", "Truncated", "Request errors",
        "Missing", "Median correct wall (s)",
    )
    quality_issues = []
    notes = []
    old_cache_counters = False
    for alias, model in info["models"].items():
        folder = directory / alias
        metadata_path = folder / "model.json"
        metadata = read_json(metadata_path) if metadata_path.exists() else {}
        results_path = folder / "results.jsonl"
        records = {}
        if results_path.exists():
            for record in read_jsonl(results_path):
                trial_id = record["trial_id"]
                if trial_id in records:
                    raise ValueError(f"Duplicate result for {trial_id} in {results_path}")
                records[trial_id] = record
        memory = metadata.get("host_memory") or {}
        model_rows.append(row(
            alias, model, (metadata.get("manifest") or {}).get("digest", "—"),
            metadata.get("status") or ("unfinished" if records else "not started"),
            gib(memory.get("min_ram_available_kib")), gib(memory.get("peak_swap_used_kib")),
        ))
        for (kind, _, _), group in performance.items():
            present = [records[trial["id"]] for trial in group if trial["id"] in records]
            rows = throughput_rows if kind == "throughput" else scored_performance_rows
            rows.append(performance_row(alias, group, present))
            old_cache_counters |= any(
                "prompt_eval_cached_count" not in record["response"] for record in valid_responses(present)
            )
        for kind, group in quality.items():
            quality_rows.append(quality_row(alias, kind, group, records, quality_issues))
        for field in ("error", "cleanup_error"):
            if field in metadata:
                notes.append(f"- {alias} {field} — {metadata[field]}")
        if memory.get("sampling_incomplete"):
            notes.append(f"- {alias} — host memory sampling was incomplete.")
        for trial_id, record in records.items():
            for field in ("error", "telemetry_error"):
                if field in record:
                    notes.append(f"- {alias} / {trial_id} — {record[field]}")
    lines.extend(["", "### Models and host memory", "", *model_rows])
    if throughput_rows:
        lines.extend(["", "### Throughput", "", *table("Model", *performance_columns), *throughput_rows])
    if scored_performance_rows:
        lines.extend([
            "", "### Scored task performance", "",
            *table("Model", "Check", *performance_columns), *scored_performance_rows,
        ])
    if old_cache_counters:
        lines.extend(["", "Some responses omit the cached-token count. Their prefill rate uses all reported input tokens."])
    if quality:
        lines.extend(["", "### Quality", "", *quality_rows])
    if quality_issues:
        lines.extend([
            "", "### Quality cases that did not pass", "",
            *table("Model", "Case", "Outcome"), *quality_issues,
        ])
    if notes:
        lines.extend(["", "### Run errors and sampling notes", "", *notes])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        report = "\n\n".join(summarize(directory) for directory in args.runs)
    except (OSError, KeyError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
