"""Compute every measured fact a report may cite, from archived runs only.

facts.json is the contract between the CLI and whoever writes the editorial
sections: agents cite numbers from here (or the generated tables), and
`lab report --check` rejects prose numbers that appear in neither.
"""

from __future__ import annotations

from collections import Counter
from statistics import median

from . import compare, decisions, grading, latency, review, translation
from .model import Family
from .runs import Run, trial_context

GIB = 1024**3


UNRECORDED = "unrecorded"  # summary key for runs that did not record their host


def rnd(value, digits=2):
    return None if value is None else round(value, digits)


def med(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None


def rate(tokens, duration_ns):
    return tokens * 1e9 / duration_ns if tokens is not None and duration_ns else None


def prefill_rate(response):
    tokens = response.get("prompt_eval_count")
    cached = response.get("prompt_eval_cached_count")
    if tokens is not None and cached is not None:
        tokens = max(0, tokens - cached)
    return rate(tokens, response.get("prompt_eval_duration"))


def ok_records(records):
    return [r for r in records if "response" in r and "error" not in r]


def totals(record: dict) -> dict:
    """Token counts and durations of a trial, summed over the turns of an agent trial."""
    responses = [turn["response"] for turn in record.get("turns", [])] + [record["response"]]
    if len(responses) == 1:
        return record["response"]
    fields = ("prompt_eval_count", "prompt_eval_cached_count", "prompt_eval_duration", "eval_count", "eval_duration",
              "load_duration")
    return {f: sum(r[f] for r in responses) for f in fields if all(r.get(f) is not None for r in responses)}


def speed_row(run: Run, alias: str, kind: str, context: int, trials: list[dict]) -> dict:
    model = run.models[alias]
    present = [model.records[t["id"]] for t in trials if t["id"] in model.records]
    good = ok_records(present)
    responses = [totals(r) for r in good]
    allocations = [r.get("running_model") or {} for r in good]
    gpu = [100 * a["size_vram"] / a["size"] for a in allocations if a.get("size") and a.get("size_vram") is not None]
    load_field = "warmup_response" if kind == "throughput" else "response"
    return {
        "run_id": run.run_id, "alias": alias, "kind": kind, "context": context,
        "planned": len(trials), "responses": len(good),
        "input_tokens": rnd(med(r.get("prompt_eval_count") for r in responses), 0),
        "output_tokens": rnd(med(r.get("eval_count") for r in responses), 0),
        "prefill_tps": rnd(med(prefill_rate(r) for r in responses)),
        "decode_tps": rnd(med(rate(r.get("eval_count"), r.get("eval_duration")) for r in responses)),
        "load_s": rnd(med((r.get(load_field) or {}).get("load_duration", 0) / 1e9 for r in good
                          if (r.get(load_field) or {}).get("load_duration") is not None)),
        "wall_s": rnd(med(r.get("wall_seconds") for r in good)),
        "allocated_context": rnd(med(a.get("context_length") for a in allocations), 0),
        "gpu_pct": rnd(med(gpu), 1),
        "vram_gib": rnd(med(a["size_vram"] / GIB for a in allocations if a.get("size_vram"))),
    }


def excerpt(record: dict | None) -> str:
    if not record:
        return ""
    if "error" in record:
        return record["error"][:160]
    response = record.get("response") or {}
    message = response.get("message") or {}
    if "answers" in response:
        return str((response["answers"].get("level") or {}).get("choice"))
    text = response.get("response") or message.get("content") or str(message.get("tool_calls") or "")
    return " ".join(text.split())[:160]


def compute(family: Family, runs: list[Run]) -> dict:
    order = list(family.candidates)
    labels = {a: c.label for a, c in family.candidates.items()}
    speed, quality, failures, memory, gaps = [], [], [], [], []
    run_entries = []
    judged, misses, short_jobs = [], [], []
    translated, translation_misses, reviews = [], [], []
    digests: dict[str, set] = {}
    sizes: dict[str, int] = {}

    for run in runs:
        groups: dict[tuple, list] = {}
        for trial in run.trials:
            if trial["kind"] == "decision":
                continue  # no token rates; decisions.py times these
            kind = "throughput" if trial["kind"] == "throughput" else "scored"
            groups.setdefault((kind, trial_context(trial)), []).append(trial)
        graded = [t for t in run.trials if t["kind"] != "throughput"]
        planned = len(run.trials) * len(run.models)
        recorded = sum(len(m.records) for m in run.models.values())
        run_entries.append({
            "run_id": run.run_id, "suite": run.suite, "status": run.status, "started_at": run.started_at,
            "finished_at": run.info.get("finished_at"), "schema": run.schema,
            "grader_version_at_run": run.info.get("grader_version"),
            "commit": run.commit, "runner_hostname": run.info.get("runner_hostname"),
            "ollama_hostname": run.ollama_hostname, "ollama_version": run.info.get("ollama_version"),
            "image": run.image, "server_env": run.server_env, "hardware": run.hardware,
            "think": run.info.get("think"), "models": list(run.models),
            "legacy_args": run.info.get("legacy_args"), "benchmark_revision": (run.info.get("source") or {}).get("benchmark_revision"),
            "contexts": sorted({trial_context(t) for t in run.trials}),
            "trials_per_model": len(run.trials), "planned": planned, "recorded": recorded,
            "archive": run.archive.name if run.archive else None, "sha256": run.sha256,
            "checksum_ok": run.checksum_ok,
        })
        gaps += [f"{run.run_id}: {note}" for note in run.notes]
        if run.checksum_ok is False:
            gaps.append(f"{run.run_id}: archive does not match SHA256SUMS")
        if run.status != "complete":
            gaps.append(f"{run.run_id}: run status {run.status}")
        for field, label in (("ollama_hostname", "Ollama hostname"), ("image", "Ollama image")):
            if not getattr(run, field):
                gaps.append(f"{run.run_id}: {label} unrecorded")
        if not run.server_env:
            gaps.append(f"{run.run_id}: server settings (OLLAMA_* such as KV cache type) unrecorded")

        misses += decisions.misses(run, order)
        reviews += review.rows(family.path, run)
        for alias, model in run.models.items():
            judged += decisions.rows(run, alias)
            short_jobs += latency.rows(run, alias)
            translated += translation.rows(run, alias)
            translation_misses += translation.misses(run, alias)
            if model.digest:
                digests.setdefault(alias, set()).add(model.digest)
            if model.size_bytes:
                sizes[alias] = model.size_bytes
            if model.status != "complete":
                gaps.append(f"{run.run_id}/{alias}: model status {model.status}"
                            + (f" ({model.metadata['error']})" if model.metadata.get("error") else ""))
            missing = [t["id"] for t in run.trials if t["id"] not in model.records]
            if missing:
                gaps.append(f"{run.run_id}/{alias}: {len(missing)} planned trials have no result")
            for (kind, context), trials in sorted(groups.items(), key=lambda x: (x[0][0] != "throughput", x[0][1])):
                speed.append(speed_row(run, alias, kind, context, trials))
            by_kind: dict[str, list] = {}
            for t in graded:
                by_kind.setdefault(t["kind"], []).append(t)
            for kind, trials in by_kind.items():
                outcomes = Counter()
                correct = []
                for t in trials:
                    record = model.records.get(t["id"])
                    outcome = grading.grade(t, record) if record else "missing"
                    outcomes[outcome] += 1
                    if outcome == "passed":
                        correct.append(record.get("wall_seconds"))
                    else:
                        failures.append({"run_id": run.run_id, "alias": alias, "trial": t["id"], "kind": kind,
                                         "outcome": outcome, "excerpt": excerpt(record)})
                quality.append({"run_id": run.run_id, "alias": alias, "kind": kind, "planned": len(trials),
                                **{o: outcomes[o] for o in (*grading.OUTCOMES, "missing")},
                                "median_correct_wall_s": rnd(med(correct))})
            host_memory = model.metadata.get("host_memory") or {}
            if host_memory:
                memory.append({"run_id": run.run_id, "alias": alias,
                               "min_ram_available_gib": rnd(host_memory["min_ram_available_kib"] / 1024**2),
                               "peak_swap_used_gib": rnd(host_memory["peak_swap_used_kib"] / 1024**2),
                               "baseline_ram_available_gib": rnd(host_memory["baseline"]["ram_available_kib"] / 1024**2)})

    for alias, values in digests.items():
        if len(values) > 1:
            gaps.append(f"{alias}: digest changed between runs ({len(values)} digests); results may mix weights")

    measured = [a for a in order if any(r["alias"] == a for r in speed + judged)]
    candidates = {a: {"label": labels[a], "tag": family.candidates[a].tag,
                      "digests": sorted(digests.get(a, ())), "size_gb": rnd(sizes[a] / 1e9) if a in sizes else None}
                  for a in measured}
    for a in order:
        if a not in measured:
            gaps.append(f"{a}: never measured in an archived run")

    known = {r.run_id for r in runs}
    unknown = [r for r in family.summary_runs if r not in known]
    if unknown:
        gaps.append(f"model.toml [report] summary_runs names missing runs: {', '.join(unknown)}")
    chosen = [r.run_id for r in runs if r.run_id in family.summary_runs] if family.summary_runs else [r.run_id for r in runs]
    # Speed and memory depend on the machine, so each host gets its own summary.
    by_host: dict[str, list[str]] = {}
    for run in runs:
        if run.run_id in chosen:
            by_host.setdefault(run.ollama_hostname or UNRECORDED, []).append(run.run_id)
    summary = {}
    for name, ids in (by_host or {UNRECORDED: []}).items():
        pick = lambda rows: [r for r in rows if r["run_id"] in ids]  # noqa: B023,E731
        aliases = measured if len(by_host) < 2 else [a for a in measured if any(r["alias"] == a for r in pick(speed + judged))]
        summary[name] = summarize(aliases, labels, latest(pick(speed), ids), pick(quality), pick(memory))
        summary[name] |= {"aliases": aliases, "runs": ids}
        if totals := latest_decisions(pick(judged), ids):
            summary[name]["decisions"] = totals
        if jobs := latency.latest(pick(short_jobs), ids):
            summary[name]["short_jobs"] = jobs
        if scenes := translation.latest(pick(translated), ids):
            summary[name]["translations"] = scenes
        if rated := review.latest(pick(reviews), ids):
            summary[name]["reviews"] = rated
    ran_on = {run.ollama_hostname.casefold() for run in runs if run.ollama_hostname}
    for serve in family.serve.values():
        if runs and serve.host not in ran_on:
            gaps.append(f"serve {serve.name}: no archived run was recorded on its host, {serve.host}")
    if family.role:
        gaps += role_gaps(family, runs)
    comparisons = [row for run in runs for row in compare.compare_run(run, order, role_reference(family, run))]
    return {
        "family": family.name, "grader_version": grading.VERSION,
        "candidate_order": measured, "candidates": candidates, "runs": run_entries,
        "summary": summary, "speed": speed, "quality": quality,
        "comparisons": comparisons, "failures": failures,
        "memory": memory, "gaps": gaps,
        **({"decisions": judged, "decision_misses": misses} if judged else {}),
        **({"short_jobs": short_jobs} if short_jobs else {}),
        **({"translations": translated, "translation_misses": translation_misses} if translated else {}),
        **({"reviews": reviews} if reviews else {}),
        **({"role": {"host": family.role.host, "needs": list(family.role.needs), "pick": family.role.pick,
                     "quants": {a: "/".join(m) for a, m in family.role.members.items()}}} if family.role else {}),
    }


def role_reference(family: Family, run: Run) -> str | None:
    """Different models have no least quantized build, so a role compares with its pick, else its first candidate."""
    if not family.role:
        return None
    return family.role.pick if family.role.pick in run.models else next((a for a in family.candidates if a in run.models), None)


def role_gaps(family: Family, runs: list[Run]) -> list[str]:
    """A role's evidence is only good for the quants and the host it names."""
    gaps = []
    here = [r for r in runs if (r.ollama_hostname or "").casefold() == family.role.host]
    if runs and not here:
        gaps.append(f"no archived run was recorded on this role's host, {family.role.host}")
    for alias, c in family.candidates.items():
        last = next((r for r in reversed(here) if alias in r.models), None)
        if last and last.models[alias].tag != c.tag:
            gaps.append(f"{alias}: the role now names {c.tag}, but its latest run, {last.run_id}, measured "
                        f"{last.models[alias].tag}; benchmark it again")
    return gaps


def latest_decisions(rows: list[dict], order: list[str]) -> dict[str, dict]:
    """Each candidate's row over all ladders, from its latest run."""
    keep = {}
    for row in sorted(rows, key=lambda r: order.index(r["run_id"])):
        keep[row["alias"]] = row  # the overall row comes last within a run
    return keep


def latest(rows: list[dict], order: list[str]) -> list[dict]:
    """One row per (kind, alias, context): the latest run wins where one host's runs overlap."""
    keep = {}
    for row in sorted(rows, key=lambda r: order.index(r["run_id"])):
        keep[(row["kind"], row["alias"], row["context"])] = row
    return list(keep.values())


def summarize(aliases, labels, speed, quality, memory) -> dict:
    """Rollups and rankings across one host's runs: the numbers a verdict usually rests on."""
    throughput = [r for r in speed if r["kind"] == "throughput" and r["decode_tps"] is not None]
    source = throughput or [r for r in speed if r["decode_tps"] is not None]
    contexts = sorted({r["context"] for r in source})
    by_context = {}
    for context in contexts:
        rows = {r["alias"]: r for r in source if r["context"] == context}
        if not rows:
            continue
        entry = {}
        for metric, better in (("decode_tps", max), ("prefill_tps", max), ("wall_s", min)):
            values = {a: r[metric] for a, r in rows.items() if r[metric] is not None}
            if not values:
                continue
            best = better(values, key=values.get)
            entry[metric] = {"best": best, "values": values,
                             "delta_pct_vs_best": {a: rnd(100 * (v - values[best]) / values[best], 1)
                                                   if values[best] else None for a, v in values.items()}}
        by_context[context] = entry

    # Reference context: the largest one at least two candidates share.
    shared = [c for c in contexts if len({r["alias"] for r in source if r["context"] == c}) >= 2]
    reference = shared[-1] if shared else (contexts[-1] if contexts else None)

    totals = {}
    for a in aliases:
        rows = [q for q in quality if q["alias"] == a]
        planned = sum(q["planned"] for q in rows)
        passed = sum(q["passed"] for q in rows)
        if planned:
            totals[a] = {"passed": passed, "planned": planned, "pass_pct": rnd(100 * passed / planned, 1)}

    min_ram = {}
    for m in memory:
        current = min_ram.get(m["alias"])
        min_ram[m["alias"]] = m["min_ram_available_gib"] if current is None else min(current, m["min_ram_available_gib"])

    pareto = []
    if reference is not None and totals:
        decode = (by_context.get(reference, {}).get("decode_tps") or {}).get("values", {})
        points = {a: (totals[a]["pass_pct"], decode[a]) for a in aliases if a in totals and a in decode}
        for a, (q, d) in points.items():
            dominated = any(q2 >= q and d2 >= d and (q2, d2) != (q, d) for b, (q2, d2) in points.items() if b != a)
            if not dominated:
                pareto.append(a)

    return {"speed_rows": [[r["run_id"], r["kind"], r["alias"], r["context"]] for r in source],
            "contexts": contexts, "reference_context": reference, "by_context": by_context,
            "quality_totals": totals, "min_ram_available_gib": min_ram, "pareto_front": pareto,
            "speed_source": "throughput" if throughput else "scored"}
