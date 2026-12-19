"""lab: benchmark, pick, set up, and serve local Ollama models.

The usual cycle, run on the Ollama host:

  lab new FAMILY          scaffold models/FAMILY (agent: pick candidates)
  lab setup FAMILY        install candidates (dry run; add --yes)
  lab bench FAMILY SUITE  preflight, then run a suite into runs/
  lab publish RUN         archive the run, commit it, and git push
  lab report FAMILY       regenerate facts, tables, and charts (agent: write verdict)
  lab select FAMILY NAME  install a tuned served tag such as *-agent
  lab cleanup FAMILY      remove unpicked tags, imports, and published runs

Every command accepts --json. Without a terminal, missing arguments are
errors that list the valid choices instead of prompts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import check, cleanup, model, preflight, publish, report, runner, trials as trial_builder
from .model import ConfigError
from .ollama import Ollama, OllamaError
from .paths import ROOT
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
    name = args.family or choose(args, "model family", model.families())
    return model.load(name)


def emit(args, data, text: str) -> None:
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    elif text:
        print(text)


def api(args) -> Ollama:
    return Ollama(getattr(args, "url", None))


# --- list -------------------------------------------------------------------

def cmd_list(args) -> int:
    names = [args.family] if args.family else model.families()
    try:
        installed = api(args).tags()
    except OllamaError:
        installed = None
    data, lines = [], []
    for name in names:
        family = model.load(name)
        entry = {"family": name, "summary": family.summary, "candidates": [], "serve": [], "suites": {}}
        lines.append(f"{name} — {family.summary}")
        for c in family.candidates.values():
            state = None if installed is None else c.tag.casefold() in installed
            entry["candidates"].append({"alias": c.alias, "tag": c.tag, "label": c.label,
                                        "default": c.default, "installed": state})
            mark = {True: "installed", False: "-", None: "?"}[state]
            lines.append(f"  {c.alias:<10} {mark:<10} {c.tag}")
        for s in family.serve.values():
            state = None if installed is None else s.tag.casefold() in installed
            entry["serve"].append({"name": s.name, "tag": s.tag, "candidate": s.candidate,
                                   "use": s.use, "installed": state})
            lines.append(f"  serve {s.name:<4} {({True: 'installed', False: '-', None: '?'}[state]):<10} {s.tag}")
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
    names = [args.family] if args.family else model.families()
    found = []
    for name in names:
        try:
            found += check.problems(model.load(name))
        except ConfigError as error:
            found.append(str(error))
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
    targets = [(f"candidate {c.alias}", c.tag, c.expect, c.setup_script) for c in candidates]
    for name in args.serve or []:
        s = family.serve[name]
        targets.append((f"serve {name}", s.tag, family.candidates[s.candidate].expect, s.setup_script))
    return targets


def script_body(path) -> list[str]:
    return [line for line in path.read_text().splitlines()
            if line.strip() and not line.startswith(("#", "here=", "source "))]


def cmd_setup(args) -> int:
    family = family_arg(args)
    static = check.problems(family)
    if static:
        raise Exit("fix the model folder first:\n" + "\n".join(static), 1)
    targets = setup_targets(family, args)
    client = api(args)
    installed = client.tags()
    plan = []
    for what, tag, expect, script in targets:
        problems, _ = install_problems(client, tag, expect, installed)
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
    for (what, tag, expect, _), p in zip(targets, plan):
        p["problems"], _ = install_problems(client, tag, expect, installed)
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


# --- parser -----------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="lab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = root.add_subparsers(dest="command", metavar="COMMAND")

    def command(name, func, help_text):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--json", action="store_true", help="machine-readable output")
        p.set_defaults(func=func)
        return p

    p = command("list", cmd_list, "Show families, candidates, served tags, suites, and install state.")
    p.add_argument("family", nargs="?")
    p.add_argument("--url", help="Ollama URL (default $LAB_OLLAMA_URL or http://127.0.0.1:11434)")

    p = command("check", cmd_check, "Validate model folders without contacting Ollama.")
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

    p = command("report", cmd_report, "Regenerate facts.json, charts, and the generated blocks of report.md.")
    p.add_argument("family", nargs="?")
    p.add_argument("--check", action="store_true",
                   help="fail if generated output is stale, editorial sections are unfinished, or prose cites unknown numbers or runs")

    p = command("publish", cmd_publish, "Archive a run into models/FAMILY/runs, commit it, and push. Dry run unless --yes.")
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
    except (ConfigError, ValueError) as error:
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
