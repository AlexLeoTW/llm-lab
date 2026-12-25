"""Remove what a family no longer needs once its pick is served.

Keeps every tag that any family serves on this host, and each served tag's base
candidate, so picks from several families stay installed side by side. On a
machine that hosts/ does not declare, it keeps the picks of every host.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import shutil
import subprocess

from . import config, hosts, model
from .model import Family
from .ollama import Ollama
from .paths import ROOT, RUNS
from .publish import marker_path, verified_published


@dataclass
class Plan:
    family: str
    keep: dict[str, str] = field(default_factory=dict)  # tag -> reason
    tags: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)  # under ollama_data/
    runs: list[str] = field(default_factory=list)  # run ids under runs/
    skipped_runs: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def commands(self) -> list[str]:
        return ([f"docker compose exec -T ollama ollama rm {tag}" for tag in self.tags]
                + [f"docker compose exec -T ollama rm -rf /root/.ollama/{path}" for path in self.imports]
                + [f"rm -rf runs/{run_id} runs/{run_id}.published.json" for run_id in self.runs])

    def as_dict(self) -> dict:
        return {**self.__dict__, "commands": self.commands()}


def served_here(family: Family, here: hosts.Host | None) -> list[model.Serve]:
    return [s for s in family.serve.values() if here is None or s.host == here.id]


def protected_tags(here: hosts.Host | None) -> dict[str, str]:
    """Every tag served on this host and its base, across all families."""
    keep = {}
    for name in model.families():
        family = model.load(name)
        for serve in served_here(family, here):
            keep[serve.tag.casefold()] = f"served by {name} ({serve.name})"
            base = family.candidates[serve.candidate].tag
            keep.setdefault(base.casefold(), f"base of {serve.tag}")
    for role, c in model.picked(here.id if here else None):
        keep.setdefault(c.tag.casefold(), f"picked for role {role.name}")
    return keep


def run_family(run_dir) -> str | None:
    try:
        info = json.loads((run_dir / "run.json").read_text())
    except (OSError, ValueError):
        return None
    return info.get("family") or info.get("profile")


def plan(api: Ollama, family: Family, keep_aliases: list[str], runs_only: bool) -> Plan:
    result = Plan(family.name)
    family.pick(keep_aliases)  # validate
    if not runs_only:
        here = hosts.current()
        keep = protected_tags(here)
        for alias in keep_aliases:
            keep.setdefault(family.candidates[alias].tag.casefold(), "kept with --keep")
        result.keep = {c.tag: keep[c.tag.casefold()] for c in family.candidates.values() if c.tag.casefold() in keep}
        decided = family.role.pick if family.role else served_here(family, here)
        if not decided and not keep_aliases:
            where = f" on {here.name}" if here else ""
            missing = "has no pick yet; set pick in role.toml" if family.role else f"serves no tag yet{where}; pick one with lab select"
            result.notes.append(f"{family.name} {missing}, or pass --keep. "
                                "Leaving its models installed.")
        else:
            installed = api.tags()
            data_dir = config.load(ROOT).data_dir
            for c in family.candidates.values():
                if c.tag.casefold() in keep:
                    continue
                if c.tag.casefold() in installed:
                    result.tags.append(c.tag)
                result.imports += [path for path in c.imports if (data_dir / path).exists()]
    if RUNS.is_dir():
        for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
            if run_family(run_dir) != family.name:
                continue
            ok, reason = verified_published(run_dir)
            if ok:
                result.runs.append(run_dir.name)
            else:
                result.skipped_runs[run_dir.name] = reason
    return result


def execute(p: Plan, log=print) -> list[str]:
    failures = []
    compose_dir = config.load(ROOT).compose_dir
    for tag in p.tags:
        log(f"ollama rm {tag}")
        if subprocess.run(["docker", "compose", "exec", "-T", "ollama", "ollama", "rm", tag], cwd=compose_dir).returncode:
            failures.append(f"could not remove {tag}")
    for path in p.imports:
        log(f"rm -rf ollama_data/{path}")
        if subprocess.run(["docker", "compose", "exec", "-T", "ollama", "rm", "-rf", "--", f"/root/.ollama/{path}"],
                          cwd=compose_dir).returncode:
            failures.append(f"could not remove ollama_data/{path}")
    for run_id in p.runs:
        log(f"rm -rf runs/{run_id}")
        shutil.rmtree(RUNS / run_id)
        marker_path(RUNS / run_id).unlink(missing_ok=True)
    return failures
