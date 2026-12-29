"""lab: benchmark, pick, set up, and serve local Ollama models.

The usual cycle, run on the Ollama host:

  lab quants REPO         list GGUF quants and whether they fit (agent: shortlist)
  lab new FAMILY          scaffold models/FAMILY from the shortlist
  lab setup FAMILY        install candidates (dry run; add --yes)
  lab bench FAMILY SUITE  preflight, then run a suite into runs/
  lab publish RUN         archive the run, commit it, and git push
  lab review RUN          rate a run's translations without seeing the model names
  lab report FAMILY       regenerate facts, tables, and charts (agent: write verdict)
  lab select FAMILY ALIAS install a tuned served tag such as *-agent (pins its weights)
  lab cleanup FAMILY      remove unpicked tags, imports, and published runs
  lab updates [FAMILY]    check whether upstream weights changed since the benchmark (read-only)
  lab adopt FAMILY ALIAS  add an upstream update as a new candidate, with a suite against the old one

FAMILY is a model folder, which picks a quant, or a role in roles/, which picks a
model for a job from those quants. select, pin, updates, and adopt take model folders only.

Every command accepts --json. Without a terminal, missing arguments are
errors that list the valid choices instead of prompts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from . import adopt, check, cleanup, hosts, judge, model, pin, preflight, publish, quants, registry, report, review, runner, scaffold, updates
from . import trials as trial_builder
from .model import ConfigError
from .ollama import Ollama, OllamaError
from .paths import MODELS, ROOT
from .verify import install_problems


class Exit(Exception):
    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


def interactive(args) -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty() and not getattr(args, "json", False)


def choose(args, what: str, options: list[str], descriptions: dict | None = None) -> str:
    if not options:
        raise Exit(f"no {what} available")
    if not interactive(args):
        raise Exit(f"choose a {what}: {', '.join(options)}")
    descriptions = descriptions or {}
    print(f"Choose a {what}:")
    for index, option in enumerate(options, 1):
        note = descriptions.get(option)
        print(f"  {index}) {option}" + (f" — {note}" if note else ""))
    while True:
        answer = input("> ").strip()
        if answer in options:
            return answer
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print(f"Enter 1–{len(options)} or a name.")


def family_arg(args) -> model.Family:
    name = args.family or choose(args, "model family or role", [*model.families(), *model.roles()])
    return model.load_any(name)


def model_arg(args) -> model.Family:
    """For commands that change one model's quants, which a role only refers to."""
    family = family_arg(args)
    if family.role:
        raise Exit(f"{family.name} is a role: it picks one of several models. Set pick in {family.folder}/role.toml, "
                   f"or name a model folder: {', '.join(dict.fromkeys(m for m, _ in family.role.members.values()))}")
    return family


def emit(args, data, text: str) -> None:
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    elif text:
        print(text)


def api(args) -> Ollama:
    return Ollama(getattr(args, "url", None))


# --- list -------------------------------------------------------------------

def cmd_list(args) -> int:
    names = [args.family] if args.family else [*model.families(), *model.roles()]
    try:
        installed = api(args).tags()
    except OllamaError:
        installed = None
    data, lines = [], []
    for name in names:
        family = model.load_any(name)
        entry = {"family": name, "summary": family.summary, "candidates": [], "serve": [], "suites": {}}
        if family.role:
            entry["role"] = {"host": family.role.host, "pick": family.role.pick}
        lines.append(f"{name} — {family.summary}" + (f" (role on {family.role.host}, pick: {family.role.pick or 'none yet'})" if family.role else ""))
        for c in family.candidates.values():
            state = None if installed is None else c.tag.casefold() in installed
            entry["candidates"].append({"alias": c.alias, "tag": c.tag, "label": c.label,
                                        "default": c.default, "installed": state})
            mark = {True: "installed", False: "-", None: "?"}[state]
            lines.append(f"  {c.alias:<10} {mark:<10} {c.tag}")
        for s in family.serve.values():
            state = None if installed is None else s.tag.casefold() in installed
            entry["serve"].append({"name": s.name, "tag": s.tag, "candidate": s.candidate, "host": s.host,
                                   "use": s.use, "installed": state})
            lines.append(f"  serve {s.name:<4} {({True: 'installed', False: '-', None: '?'}[state]):<10} {s.tag} ({s.host})")
        for suite in family.suites.values():
            entry["suites"][suite.name] = {"description": suite.description, "candidates": list(suite.candidates)}
            lines.append(f"  suite {suite.name:<12} {suite.description}")
        data.append(entry)
    if installed is None:
        lines.append(f"(Ollama unreachable at {api(args).url}; install state unknown)")
    emit(args, data, "\n".join(lines))
    return 0


# --- check ------------------------------------------------------------------

def cmd_check(args) -> int:
    names = [args.family] if args.family else [*model.families(), *model.roles()]
    found = []
    for name in names:
        try:
            found += check.problems(model.load_any(name))
        except ConfigError as error:
            found.append(str(error))
    if not args.family and registry.stale():
        found.append("docs/models.md is stale; run lab registry")
    emit(args, {"ok": not found, "problems": found},
         "\n".join(found) if found else f"OK: {', '.join(names)}")
    return 1 if found else 0


# --- setup ------------------------------------------------------------------

def setup_targets(family: model.Family, args):
    if args.serve:
        unknown = [s for s in args.serve if s not in family.serve]
        if unknown:
            raise Exit(f"unknown serve names: {', '.join(unknown)}. Choose from: {', '.join(family.serve) or 'none'}")
    candidates = family.pick(args.aliases) if args.aliases else ([] if args.serve else family.default_candidates)
    targets = [(f"candidate {c.alias}", c.tag, c, c.setup_script) for c in candidates]
    for name in args.serve or []:
        s = family.serve[name]
        here = hosts.current()
        if here and s.host != here.id:
            raise Exit(f"{s.tag} is served on {s.host}, not on this host ({here.id})")
        # A served tag is built FROM its candidate, so it must hold the same pinned weights.
        targets.append((f"serve {name}", s.tag, family.candidates[s.candidate], s.setup_script))
    return targets


def script_body(path) -> list[str]:
    return [line for line in path.read_text().splitlines()
            if line.strip() and not line.startswith(("#", "here=", "source "))]


def cmd_setup(args) -> int:
    family = family_arg(args)
    static = check.problems(family)
    if static:
        raise Exit("fix the folder first:\n" + "\n".join(static), 1)
    targets = setup_targets(family, args)
    client = api(args)
    installed = client.tags()
    plan = []
    for what, tag, base, script in targets:
        problems, _ = install_problems(client, tag, base.expect, installed, base.weights)
        plan.append({"target": what, "tag": tag, "ready": not problems, "problems": problems,
                     "script": str(script.relative_to(ROOT)), "actions": script_body(script)})
    todo = [p for p in plan if args.force or not p["ready"]]

    if not args.yes:
        lines = []
        for p in plan:
            if p in todo:
                lines.append(f"{p['target']}: would run {p['script']}")
                lines += [f"    {line}" for line in p["actions"]]
                lines += [f"    ! {problem}" for problem in p["problems"]]
            else:
                lines.append(f"{p['target']}: ready ({p['tag']})")
        if todo:
            lines.append("Dry run. Re-run with --yes to make these changes.")
        emit(args, {"dry_run": True, "plan": plan}, "\n".join(lines))
        return 0

    for p in todo:
        if not args.json:
            print(f"==> {p['target']}: {p['script']}", flush=True)
        result = subprocess.run(["bash", str(ROOT / p["script"])], cwd=ROOT,
                                stdout=sys.stderr if args.json else None)
        p["exit_code"] = result.returncode
    installed = client.tags()
    failed = False
    for (what, tag, base, _), p in zip(targets, plan):
        p["problems"], _ = install_problems(client, tag, base.expect, installed, base.weights)
        p["ready"] = not p["problems"]
        failed |= not p["ready"]
    lines = [f"{p['target']}: {'ready' if p['ready'] else 'FAILED'} ({p['tag']})"
             + "".join(f"\n    ! {x}" for x in p["problems"]) for p in plan]
    emit(args, {"dry_run": False, "plan": plan}, "\n".join(lines))
    return 1 if failed else 0


# --- preflight and bench ----------------------------------------------------

def suite_arg(args, family: model.Family) -> model.Suite:
    # Prompt when interactive; otherwise fall back to the family's default suite.
    if args.suite is None and (interactive(args) or family.default_suite is None):
        args.suite = choose(args, f"suite for {family.name}", list(family.suites),
                            {name: s.description for name, s in family.suites.items()})
    return family.suite(args.suite)


def prepare(args):
    family = family_arg(args)
    suite = suite_arg(args, family)
    candidates = family.pick(args.models or suite.candidates)
    trials = trial_builder.build(family, suite)
    client = Ollama(args.url, timeout=args.timeout)
    if args.local and not client.is_local:
        raise Exit("--local needs a loopback Ollama URL")
    options = preflight.Options(allow_dirty=args.allow_dirty, ollama_hostname=args.ollama_hostname,
                                skip_inference=getattr(args, "static", False))
    log = (lambda m: print(m, file=sys.stderr, flush=True)) if args.json else (lambda m: print(m, flush=True))
    report = preflight.run(client, family, suite, candidates, trials, options, progress=log)
    return family, suite, candidates, trials, client, report, log


def cmd_preflight(args) -> int:
    *_, report, _ = prepare(args)
    emit(args, report.as_dict(), "\n".join(report.lines() + [
        "Preflight passed." if report.ok else "Preflight failed. Nothing was run."]))
    return 0 if report.ok else 1


def cmd_bench(args) -> int:
    family, suite, candidates, trials, client, report, log = prepare(args)
    if not args.json:
        print("\n".join(report.lines()))
    if not report.ok:
        emit(args, {"preflight": report.as_dict(), "run": None}, "Preflight failed. Nothing was run.")
        return 1
    directory, info = runner.run(client, family, suite, candidates, trials, report, args.runtime_note,
                                 out=args.out, log=log)
    rel = directory.relative_to(ROOT) if directory.is_relative_to(ROOT) else directory
    emit(args, {"run_id": info["run_id"], "path": str(rel), "status": info["status"]},
         f"Run {info['run_id']}: {info['status']}. Next: lab publish {info['run_id']}")
    return 0 if info["status"] == "complete" else 1


# --- publish and cleanup ----------------------------------------------------

def cmd_publish(args) -> int:
    if not args.run:
        runs = sorted((p.name for p in runner.RUNS.iterdir()
                       if p.is_dir() and not publish.marker_path(p).exists()), reverse=True) if runner.RUNS.is_dir() else []
        args.run = choose(args, "unpublished run", runs)
    plan = publish.plan(args.run)
    push = not args.no_push
    if not args.yes:
        lines = [f"Would publish {plan.run_id} ({plan.status}) on branch {plan.branch}:"]
        lines += [f"  {step}" for step in plan.actions(push)] + [f"  ! {w}" for w in plan.warnings]
        lines.append("Dry run. Re-run with --yes to commit" + (" and push." if push else "."))
        emit(args, {"dry_run": True, **plan.as_dict(push)}, "\n".join(lines))
        return 0
    log = (lambda m: print(m, file=sys.stderr)) if args.json else print
    marker = publish.execute(plan, push=push, log=log)
    emit(args, {"dry_run": False, **plan.as_dict(push), **marker},
         f"Published {plan.run_id} in {marker['commit'][:12]}"
         + (" and pushed." if marker["pushed"] else " (not pushed)."))
    return 0


def cmd_cleanup(args) -> int:
    family = family_arg(args)
    plan = cleanup.plan(api(args), family, args.keep or [], args.runs_only)
    lines = [f"Keep {tag} — {why}" for tag, why in plan.keep.items()] + [f"Note: {n}" for n in plan.notes]
    lines += [f"Skip runs/{run_id} — {why}" for run_id, why in plan.skipped_runs.items()]
    commands = plan.commands()
    if not commands:
        emit(args, {"dry_run": not args.yes, **plan.as_dict()}, "\n".join(lines + ["Nothing to remove."]))
        return 0
    if not args.yes:
        lines += ["Would run:"] + [f"  {c}" for c in commands] + ["Dry run. Re-run with --yes to remove these."]
        emit(args, {"dry_run": True, **plan.as_dict()}, "\n".join(lines))
        return 0
    failures = cleanup.execute(plan, log=(lambda m: print(m, file=sys.stderr)) if args.json else print)
    emit(args, {"dry_run": False, **plan.as_dict(), "failures": failures},
         "\n".join(failures) if failures else "Cleanup finished.")
    return 1 if failures else 0


# --- report -----------------------------------------------------------------

def cmd_report(args) -> int:
    family = family_arg(args)
    rel = lambda p: str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)  # noqa: E731
    if args.check:
        problems = report.check(family)
        emit(args, {"ok": not problems, "problems": problems},
             "\n".join(problems) if problems else f"{rel(family.path / 'report.md')} is current and complete.")
        return 1 if problems else 0
    changed = report.write(report.build(family))
    todo = report.TODO.search(report.editorial_text((family.path / "report.md").read_text()))
    lines = [f"updated {rel(p)}" for p in changed] or ["Already current."]
    if todo:
        lines.append(f"Editorial sections still need writing; use {rel(family.path / 'facts.json')}, "
                     f"then run: lab report {family.name} --check")
    emit(args, {"changed": [rel(p) for p in changed], "facts": rel(family.path / "facts.json"),
                "editorial_todo": bool(todo)}, "\n".join(lines))
    return 0


# --- review -----------------------------------------------------------------

def cmd_review(args) -> int:
    run = review.find(args.run)
    rel = lambda p: str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)  # noqa: E731
    path = review.home(run)
    stored = review.load(path)
    if not args.ratings and not args.judge:
        page = review.PAGES / f"{run.run_id}.html"
        content = review.page(run, stored)
        page.parent.mkdir(exist_ok=True)
        page.write_text(content, encoding="utf-8")
        emit(args, {"page": rel(page)}, f"Wrote {rel(page)}. Open it in a browser, score the lines, save the ratings, then run: "
             f"lab review {run.run_id} --ratings FILE")
        return 0
    name = args.judge.rpartition("/")[2] if args.judge else None
    if not args.replace and (name in stored["judges"] if name else stored["ratings"]):
        raise Exit(f"{rel(path)} already has {f'scores from {name}' if name else 'your ratings'}; pass --replace to overwrite them")
    if args.ratings:
        data = json.loads(args.ratings.read_text(encoding="utf-8"))
    else:
        log = lambda m: print(m, file=sys.stderr)  # noqa: E731
        data = {"run_id": run.run_id, **judge.run(args.judge, review.items(run), review.PAGES / "judges" / run.run_id / name, log)}
    new = review.read_judge(run, data) if name else review.read_ratings(run, data)
    stored = review.load(path)  # another judge may have finished in the meantime
    if name:
        stored["judges"][name] = new
    else:
        stored["ratings"] = new
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"run_id": run.run_id, "ratings": stored["ratings"], "judges": stored["judges"]}, ensure_ascii=False)
                    + "\n", encoding="utf-8")
    scored, total = len(review.combine(run, stored)), len(review.items(run))
    emit(args, {"ratings": rel(path), "scenes": scored, "unfinished": total - scored},
         f"Wrote {rel(path)}: {scored} of {total} scenes have a score for every line. Next: "
         + (f"lab review {run.run_id}" if name else f"lab report {run.family}"))
    return 0


# --- new, quants, select, registry -------------------------------------------

def show_files(root, files: dict[str, str]) -> list[str]:
    lines = []
    for rel, content in files.items():
        lines.append(f"--- {(root / rel).relative_to(ROOT) if (root / rel).is_relative_to(ROOT) else root / rel}")
        lines += [f"    {line}" for line in content.rstrip().splitlines()]
    return lines


def key_values(items, what) -> dict[str, str]:
    result = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise Exit(f"{what} must be KEY=VALUE, got {item!r}")
        result[key] = value
    return result


def cmd_new(args) -> int:
    specs = [scaffold.CandidateSpec.parse(text) for text in args.candidate or []]
    labels = key_values(args.label, "--label")
    for spec in specs:
        spec.label = labels.get(spec.alias)
    files = scaffold.new_family(args.family, args.summary, specs, args.renderer, args.parser, args.think,
                                not args.no_tools)
    root = MODELS / args.family
    if root.exists():
        raise Exit(f"models/{args.family} already exists")
    if not args.yes:
        emit(args, {"dry_run": True, "files": files},
             "\n".join(show_files(root, files) + ["Dry run. Re-run with --yes to write these files."]))
        return 0
    scaffold.write_files(root, files)
    problems = check.problems(model.load(args.family))
    emit(args, {"dry_run": False, "files": list(files), "problems": problems},
             "\n".join([f"Created models/{args.family}."] + problems + [
                 "Next: edit [sampling] from the model card, then "
                 f"lab setup {args.family} --yes && lab bench {args.family} smoke"]))
    return 1 if problems else 0


def cmd_quants(args) -> int:
    try:
        result = quants.list_quants(args.repo, args.revision)
    except quants.QuantsError as error:
        raise Exit(str(error), 1)
    host = hosts.get(args.host) if args.host else hosts.current()
    budget = args.budget_gib or (host.model_memory_gib if host else None)
    if args.host and budget is None:
        raise Exit(f"hosts/{host.id}.toml sets no model_memory_gib; pass --budget-gib")
    quants.add_fit(result, args.context, budget, args.kv_bytes_per_token)
    fit = result["fit"]
    lines = [f"{result['repo']} @ {result['revision'][:12]} ({result['architecture'] or 'architecture ?'}, "
             f"trained context {result['context_length'] or '?'})",
             f"Budget {fit['budget_gib']} GiB at {fit['context']:,} tokens; KV cache {fit['kv_basis']}"
             + (f" ({fit['kv_cache_gib']} GiB)" if fit["kv_cache_gib"] is not None else ""), ""]
    for q in result["quants"]:
        mark = {True: "fits", False: "too big", None: "?"}[q["fits"]]
        source = q["ollama_pull"] or f"hf download ({q['shards']} file(s): {q['files'][0]})"
        lines.append(f"  {q['quant']:<14} {q['size_gb']:>7.2f} GB  ~{q['estimated_gib']:>6.1f} GiB  {mark:<8} {source}")
    if result["projectors"]:
        lines.append(f"  projectors: {', '.join(p['path'] for p in result['projectors'])}")
    if result["drafters"]:
        lines.append(f"  drafters (MTP/speculative, not candidates): {', '.join(d['path'] for d in result['drafters'])}")
    emit(args, result, "\n".join(lines))
    return 0


def default_context(family: model.Family, alias: str, host: str) -> int | None:
    """The largest context alias completed in a run on host, or in one that recorded no host."""
    facts_path = family.path / "facts.json"
    if not facts_path.exists():
        return None
    facts = json.loads(facts_path.read_text())
    elsewhere = {r["run_id"] for r in facts.get("runs", []) if (r["ollama_hostname"] or host).casefold() != host}
    measured = [r["context"] for r in facts["speed"]
                if r["alias"] == alias and r.get("run_id") not in elsewhere and r["responses"] == r["planned"] > 0]
    return max(measured, default=None)


def cmd_select(args) -> int:
    family = model_arg(args)
    if args.candidate not in family.candidates:
        raise Exit(f"unknown candidate {args.candidate!r}. Choose from: {', '.join(family.candidates)}")
    name = args.name
    if not model.ALIAS.fullmatch(name):
        raise Exit("--as must be a short lowercase name such as agent or pi")
    if name in family.serve and not args.replace:
        raise Exit(f"{family.name} already serves {name!r} ({family.serve[name].tag}); pass --replace to change it")
    # A replaced pick keeps its served tag, use, and parameters (num_ctx included), so clients
    # see the new base under the old name with the old settings; --param and --num-ctx override.
    current = family.serve.get(name)
    here = hosts.current()
    if args.host:
        host = hosts.get(args.host).id
    elif current or here:
        host = current.host if current else here.id
    else:
        raise Exit(f"this machine is not in hosts/; pass --host: {', '.join(hosts.load())}")
    if here and host != here.id and not args.no_install:
        raise Exit(f"{name} is for {host}, not this host ({here.id}); pass --no-install and install it there")
    modelfile = current.path / "Modelfile" if current else None
    kept = scaffold.modelfile_params(modelfile.read_text()) if modelfile and modelfile.is_file() else []
    measured = default_context(family, args.candidate, host)
    num_ctx = args.num_ctx or dict(kept).get("num_ctx") or measured
    if not num_ctx:
        raise Exit(f"no archived run on {host} completed {args.candidate} at any context; pass --num-ctx")
    base = kept if any(k == "num_ctx" for k, _ in kept) else [("num_ctx", ""), *kept]
    params = scaffold.serve_params(base, {"num_ctx": str(num_ctx), **key_values(args.param, "--param")})
    warnings = []
    if not measured or int(num_ctx) > measured:
        warnings.append(f"no archived run on {host} completed {args.candidate} at {int(num_ctx):,} tokens "
                        f"(largest: {f'{measured:,}' if measured else 'none'}); benchmark it at that context first")
    tag = args.tag or (current.tag if current else f"{family.name}:{args.candidate}-{name}")
    use = args.use if args.use is not None else (current.use if current else "")
    files = scaffold.serve_files(family, args.candidate, name, tag, params)
    root = family.path / "serve" / name
    toml_entry = scaffold.serve_toml(name, tag, args.candidate, host, use)
    weights = pin.plan(family, [args.candidate])[0]
    if weights.problem:
        raise Exit(f"cannot pin {args.candidate}: {weights.problem}", 1)
    plan = show_files(root, files) + [f"--- append to models/{family.name}/model.toml", *[f"    {l}" for l in toml_entry.strip().splitlines()],
                                      *pin_lines(family, [weights]), "--- regenerate docs/models.md"]
    plan += [f"! {w}" for w in warnings]
    if kept:
        plan.append(f"Kept the parameters of the current {name} tag; pass --param KEY=VALUE to change one.")
    if not args.yes:
        emit(args, {"dry_run": True, "tag": tag, "files": files, "toml": toml_entry, "pin": weights.as_dict(),
                    "warnings": warnings},
             "\n".join(plan + ["Dry run. Re-run with --yes to write these files and install the tag."]))
        return 0
    toml_path = family.path / "model.toml"
    text = toml_path.read_text()
    if name in family.serve:
        text = re.sub(rf"\n\[serve\.{re.escape(name)}\]\n(?:(?!\n\[).)*", "", text, flags=re.DOTALL)
    text = pin.set_weights(text, args.candidate, weights.weights)
    toml_path.write_text(text.rstrip() + "\n" + toml_entry)
    scaffold.write_files(root, files)
    family = model.load(family.name)
    problems = check.problems(family)
    if problems:
        raise Exit("\n".join(problems), 1)
    registry.write()
    if args.no_install:
        emit(args, {"dry_run": False, "tag": tag, "installed": False}, f"Wrote {tag}; install with lab setup {family.name} --serve {name} --yes")
        return 0
    args.aliases, args.serve, args.force = [], [name], args.replace
    return cmd_setup(args)


def pin_lines(family: model.Family, pins: list[pin.Pin]) -> list[str]:
    lines = []
    for p in pins:
        if p.problem:
            lines.append(f"! {p.alias}: {p.problem}")
        elif p.changes:
            lines += [f"--- set weights of [candidates.{p.alias}] in models/{family.name}/model.toml "
                      f"(measured in {', '.join(p.runs)})", *[f"    {w}" for w in p.weights]]
        else:
            lines.append(f"{p.alias}: already pinned to the weights measured in {', '.join(p.runs)}")
    return lines


def cmd_pin(args) -> int:
    family = model_arg(args)
    aliases = args.aliases or list(dict.fromkeys(s.candidate for s in family.serve.values()))
    if not aliases:
        raise Exit(f"{family.name} serves no tags; name the candidates to pin")
    pins = pin.plan(family, aliases)
    failed = any(p.problem for p in pins)
    lines = pin_lines(family, pins)
    todo = [p for p in pins if p.changes]
    if not args.yes or failed or not todo:
        if todo and not failed:
            lines.append("Dry run. Re-run with --yes to write model.toml.")
        emit(args, {"dry_run": True, "pins": [p.as_dict() for p in pins]}, "\n".join(lines))
        return 1 if failed else 0
    toml_path = family.path / "model.toml"
    text = toml_path.read_text()
    for p in todo:
        text = pin.set_weights(text, p.alias, p.weights)
    toml_path.write_text(text)
    model.load(family.name)  # the result must still parse
    emit(args, {"dry_run": False, "pins": [p.as_dict() for p in pins]},
         f"Pinned {', '.join(p.alias for p in todo)} in models/{family.name}/model.toml. "
         f"Next: lab setup {family.name} --serve NAME (dry run) to verify the installed tags.")
    return 0


def cmd_updates(args) -> int:
    names = [args.family] if args.family else model.families()
    if args.aliases and not args.family:
        raise Exit("name a family to check specific candidates")
    results, lines = [], []
    for name in names:
        family = model.load(name)
        aliases = args.aliases or (list(family.candidates) if args.all else
                                   list(dict.fromkeys(s.candidate for s in family.serve.values())))
        if not aliases:
            lines.append(f"{name}: serves no tags; pass --all or name candidates")
            continue
        for c in updates.run(family, aliases):
            results.append({"family": name, **c.as_dict()})
            lines.append(f"{name} {c.alias:<10} {c.status:<8} {c.tag}\n    {c.source}: {c.detail}")
    found = [r for r in results if r["status"] != "current"]
    if any(r["status"] == "updated" for r in found):
        lines.append("Upstream changed. To adopt it, add the new build as its own candidate, benchmark it "
                     "against the current one, and pick again (docs/runbook.md, Pinned weights).")
    emit(args, {"ok": not found, "checks": results}, "\n".join(lines))
    return 1 if found else 0


def cmd_adopt(args) -> int:
    family = model_arg(args)
    try:
        plan = adopt.plan(family, args.alias, args.new, args.suite)
    except adopt.AdoptError as error:
        raise Exit(str(error), 1)
    lines = [f"{plan.old}: {plan.detail}"] + show_files(family.path, plan.files)
    lines += [f"--- append to models/{family.name}/model.toml", *[f"    {l}" for l in plan.toml.strip().splitlines()]]
    if not args.yes:
        emit(args, {"dry_run": True, **plan.as_dict()},
             "\n".join(lines + ["Dry run. Re-run with --yes to write these files."]))
        return 0
    scaffold.write_files(family.path, plan.files)
    toml_path = family.path / "model.toml"
    toml_path.write_text(toml_path.read_text().rstrip() + "\n" + plan.toml)
    problems = check.problems(model.load(family.name))
    if problems:
        raise Exit("\n".join(problems), 1)
    served = [s.name for s in family.serve.values() if s.candidate == plan.old]
    pick = (f"lab select {family.name} {plan.new} --as {served[0]} --replace --yes" if served
            else f"lab select {family.name} {plan.new} --as NAME --yes")
    steps = [f"lab setup {family.name} {plan.old} {plan.new} --yes", f"lab bench {family.name} {plan.suite}",
             "lab publish RUN_ID --yes", f"lab report {family.name}  (then say in the report whether the update holds up)",
             f"if it does: {pick}"]
    emit(args, {"dry_run": False, **plan.as_dict(), "next": steps},
         "\n".join([f"Added candidate {plan.new} ({plan.tag}) and suite {plan.suite}. Next:"] + [f"  {s}" for s in steps]))
    return 0


def cmd_registry(args) -> int:
    if bool(args.host) != bool(args.out):
        raise Exit("--host and --out go together")
    path = content = None
    if args.host:
        path, content = args.out, registry.render_host(hosts.get(args.host), registry.web_url())
    name = args.out or "docs/models.md"
    if args.check:
        stale = registry.stale(path, content)
        emit(args, {"ok": not stale}, f"{name} is stale; regenerate it without --check" if stale else f"{name} is current.")
        return 1 if stale else 0
    changed = registry.write(path, content)
    emit(args, {"changed": changed}, f"updated {name}" if changed else "Already current.")
    return 0


# --- parser -----------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="lab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = root.add_subparsers(dest="command", metavar="COMMAND")

    def command(name, func, help_text):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--json", action="store_true", help="machine-readable output")
        p.set_defaults(func=func)
        return p

    p = command("list", cmd_list, "Show families, roles, candidates, served tags, suites, and install state.")
    p.add_argument("family", nargs="?")
    p.add_argument("--url", help="Ollama URL (default $LAB_OLLAMA_URL or http://127.0.0.1:11434)")

    p = command("check", cmd_check, "Validate model folders and roles without contacting Ollama.")
    p.add_argument("family", nargs="?")

    p = command("setup", cmd_setup, "Install candidates or served tags by running their setup.sh. Dry run unless --yes.")
    p.add_argument("family", nargs="?")
    p.add_argument("aliases", nargs="*", help="candidates (default: those marked default)")
    p.add_argument("--serve", action="append", metavar="NAME", help="also set up a served tag, e.g. agent")
    p.add_argument("--yes", action="store_true", help="run the scripts")
    p.add_argument("--force", action="store_true", help="re-run scripts for targets that already verify")
    p.add_argument("--url")
    for name, func, help_text in (
        ("preflight", cmd_preflight, "Check host, installs, loading at max context, and a smoke answer. Runs nothing else."),
        ("bench", cmd_bench, "Run preflight, then the suite, saving raw responses under runs/."),
    ):
        p = command(name, func, help_text)
        p.add_argument("family", nargs="?")
        p.add_argument("suite", nargs="?")
        p.add_argument("--models", nargs="+", metavar="ALIAS", help="run a subset of the suite's candidates")
        p.add_argument("--url", help="Ollama URL (default $LAB_OLLAMA_URL or http://127.0.0.1:11434)")
        p.add_argument("--local", action="store_true", help="require Ollama on this machine")
        p.add_argument("--ollama-hostname", help="hostname of a remote Ollama server")
        p.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (recorded)")
        p.add_argument("--timeout", type=float, default=7200, help="inference timeout in seconds")
        if name == "preflight":
            p.add_argument("--static", action="store_true", help="skip the load and smoke inference checks")
        else:
            p.add_argument("--runtime-note", action="append", default=[], help="record a server detail, e.g. driver")
            p.add_argument("--out", type=Path, help="new directory for the run (default runs/<run-id>)")

    p = command("new", cmd_new, "Scaffold models/FAMILY: model.toml and one setup.sh per candidate. Dry run unless --yes.")
    p.add_argument("family")
    p.add_argument("--summary", required=True, help="one line: the model and what it is for")
    p.add_argument("--candidate", action="append", metavar="ALIAS=SOURCE",
                   help="Ollama tag or hf.co/ORG/REPO:QUANT; repeat per candidate")
    p.add_argument("--label", action="append", metavar="ALIAS=LABEL", help="display name, e.g. q8='Unsloth Q8'")
    p.add_argument("--renderer", help="rebuild hf.co candidates with this Ollama renderer")
    p.add_argument("--parser", help="rebuild hf.co candidates with this Ollama parser")
    p.add_argument("--think", default="auto", help="auto, on, off, or a level such as high")
    p.add_argument("--no-tools", action="store_true", help="the model has no native tool calling")
    p.add_argument("--yes", action="store_true", help="write the files")

    p = command("quants", cmd_quants, "List a Hugging Face repo's GGUF quants with sizes and a rough memory fit.")
    p.add_argument("repo", help="e.g. unsloth/flint-v1.1-GGUF or hf.co/unsloth/flint-v1.1-GGUF")
    p.add_argument("--revision", default="main")
    p.add_argument("--context", type=int, default=262144, help="target num_ctx for the fit estimate")
    p.add_argument("--budget-gib", type=float, help="memory for the model (default: model_memory_gib of the host, else this "
                   "machine's RAM minus 8 GiB)")
    p.add_argument("--host", help="estimate the fit on this host from hosts/ (default: this machine)")
    p.add_argument("--kv-bytes-per-token", type=float,
                   help="KV cache bytes per token (2 x layers x kv_heads x head_dim x bytes per element)")

    p = command("select", cmd_select, "Pick a candidate: write serve/NAME, add it to model.toml and docs/models.md, install it.")
    p.add_argument("family")
    p.add_argument("candidate")
    p.add_argument("--as", dest="name", default="agent", help="served tag suffix, e.g. agent or pi (default agent)")
    p.add_argument("--tag", help="served Ollama tag (default: the replaced tag, else FAMILY:CANDIDATE-NAME)")
    p.add_argument("--num-ctx", type=int, help="default: the replaced tag's, else the largest context the candidate "
                   "completed in archived runs")
    p.add_argument("--param", action="append", metavar="KEY=VALUE",
                   help="Modelfile PARAMETER, e.g. temperature=1.0; with --replace, overrides the kept one")
    p.add_argument("--host", help="host that serves it, from hosts/ (default: the replaced tag's, else this machine)")
    p.add_argument("--use", help="what the tag is for, shown in docs/models.md")
    p.add_argument("--replace", action="store_true", help="change an existing served tag")
    p.add_argument("--no-install", action="store_true", help="write files only")
    p.add_argument("--yes", action="store_true", help="write and install")
    p.add_argument("--url")

    p = command("pin", cmd_pin,
                "Pin candidates to the weight digests their archived runs measured. Dry run unless --yes.")
    p.add_argument("family", nargs="?")
    p.add_argument("aliases", nargs="*", help="candidates (default: the base of every served tag)")
    p.add_argument("--yes", action="store_true", help="write model.toml")

    p = command("updates", cmd_updates,
                "Check whether upstream weights changed since the benchmark. Read-only; exits 1 on any change or unknown.")
    p.add_argument("family", nargs="?", help="default: every family")
    p.add_argument("aliases", nargs="*", help="candidates (default: the base of every served tag)")
    p.add_argument("--all", action="store_true", help="check every candidate, not only served bases")

    p = command("adopt", cmd_adopt,
                "Add an upstream update of an hf_download candidate as a new candidate, plus a suite that runs "
                "it against the old one. Dry run unless --yes.")
    p.add_argument("family")
    p.add_argument("alias", help="the candidate lab updates reported as updated")
    p.add_argument("--as", dest="new", help="alias for the new candidate (default ALIAS-<revision>)")
    p.add_argument("--suite", help="copy the blocks of this suite (default: the family's default suite)")
    p.add_argument("--yes", action="store_true", help="write the files")

    p = command("registry", cmd_registry, "Regenerate docs/models.md from every family's served tags, or one host's page elsewhere.")
    p.add_argument("--host", help="write only this host's picks, with their numbers and links to this repository; needs --out")
    p.add_argument("--out", type=Path, metavar="FILE", help="the page to write, in the repository that runs the host")
    p.add_argument("--check", action="store_true")

    p = command("report", cmd_report, "Regenerate facts.json, charts, and the generated blocks of report.md.")
    p.add_argument("family", nargs="?")
    p.add_argument("--check", action="store_true",
                   help="fail if generated output is stale, editorial sections are unfinished, or prose cites unknown numbers or runs")

    p = command("review", cmd_review, "Write a page that shows a run's translations under letters, to rate them blind. With --ratings, "
                "store the scores saved from that page for lab report.")
    p.add_argument("run", help="run id, raw or published")
    p.add_argument("--ratings", type=Path, metavar="FILE", help="ratings saved from the page")
    p.add_argument("--judge", metavar="MODEL", help="let this model score the run through omp, such as openai-codex/gpt-6.3-astra; "
                   "with --ratings, store that file as this judge's scores")
    p.add_argument("--replace", action="store_true", help="overwrite the stored scores of this judge, or your own")

    p = command("publish", cmd_publish, "Archive a run into its model or role folder, commit it, and push. Dry run unless --yes.")
    p.add_argument("run", nargs="?", help="run id under runs/ (default: pick an unpublished one)")
    p.add_argument("--yes", action="store_true", help="write, commit, and push")
    p.add_argument("--no-push", action="store_true", help="commit only; cleanup keeps the raw run until pushed")

    p = command("cleanup", cmd_cleanup,
                "Remove a family's unserved tags, their imported GGUFs, and runs whose push is verified. Dry run unless --yes.")
    p.add_argument("family", nargs="?")
    p.add_argument("--keep", nargs="+", metavar="ALIAS", help="also keep these candidates installed")
    p.add_argument("--runs-only", action="store_true", help="only remove published raw runs")
    p.add_argument("--yes", action="store_true", help="remove")
    p.add_argument("--url")
    return root


def main(argv=None) -> int:
    root = parser()
    args = root.parse_args(argv)
    if not args.command:
        root.print_help()
        return 2
    try:
        return args.func(args)
    except (ConfigError, ValueError, FileNotFoundError) as error:
        print(f"lab: {error}", file=sys.stderr)
        return 2
    except Exit as error:
        print(f"lab: {error}", file=sys.stderr)
        return error.code
    except publish.PublishError as error:
        print(f"lab: {error}", file=sys.stderr)
        return 1
    except OllamaError as error:
        print(f"lab: Ollama: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("lab: interrupted", file=sys.stderr)
        return 130
