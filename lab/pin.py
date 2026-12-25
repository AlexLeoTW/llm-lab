"""Pin candidates to the weights their archived runs measured: `weights` in model.toml.

The digests come from the /api/show Modelfile each run archived, so a pin always
names weights that were benchmarked. Preflight and lab setup then refuse any
installed tag whose blobs differ, including newer weights pulled from upstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from . import runs
from .model import Family, load_role, roles
from .verify import weight_digests


@dataclass
class Pin:
    alias: str
    current: tuple[str, ...]
    weights: tuple[str, ...] = ()
    runs: list[str] = field(default_factory=list)
    problem: str | None = None

    @property
    def changes(self) -> bool:
        return not self.problem and self.weights != self.current

    def as_dict(self) -> dict:
        return {"alias": self.alias, "weights": list(self.weights), "current": list(self.current),
                "runs": self.runs, "changes": self.changes, "problem": self.problem}


def archived_weights(family: Family) -> dict[str, dict[tuple[str, ...], list[str]]]:
    """alias -> {weights: [run ids]} over every archived run that recorded /api/show, roles' runs included."""
    found: dict[str, dict[tuple[str, ...], list[str]]] = {}
    measured = [(run, {a: a for a in run.models}) for run in runs.family_runs(family.path)]
    for role in map(load_role, roles()):
        aliases = {alias: quant for alias, (name, quant) in role.role.members.items() if name == family.name}
        measured += [(run, aliases) for run in runs.family_runs(role.path)] if aliases else []
    for run, aliases in measured:
        for alias, m in run.models.items():
            own = aliases.get(alias)
            if own is None or (own != alias and m.tag != family.candidates[own].tag):
                continue
            digests = tuple(weight_digests(m.metadata.get("show") or {}))
            if digests:
                found.setdefault(own, {}).setdefault(digests, []).append(run.run_id)
    return found


def plan(family: Family, aliases: list[str]) -> list[Pin]:
    evidence = archived_weights(family)
    pins = []
    for c in family.pick(aliases):
        pin = Pin(c.alias, c.weights)
        seen = evidence.get(c.alias, {})
        if not seen:
            pin.problem = "no archived run recorded its /api/show weights"
        elif len(seen) > 1:
            pin.problem = (f"archived runs measured {len(seen)} different builds ("
                           + "; ".join(f"{', '.join(r)}" for r in seen.values())
                           + "); split them into separate candidates first")
        else:
            (pin.weights, pin.runs), = seen.items()
            if c.weights and sorted(c.weights) != sorted(pin.weights):
                pin.problem = "model.toml pins other weights than the archived runs measured"
        pins.append(pin)
    return pins


def set_weights(text: str, alias: str, weights: tuple[str, ...]) -> str:
    """Write `weights = [...]` into [candidates.ALIAS], replacing an existing line."""
    section = re.compile(rf"(^\[candidates\.{re.escape(alias)}\]\n)((?:(?!\[).*\n?)*)", re.MULTILINE)
    match = section.search(text)
    if not match:
        raise ValueError(f"model.toml has no [candidates.{alias}] section")
    line = "weights = [" + ", ".join(f'"{w}"' for w in weights) + "]\n"
    body = re.sub(r"^weights\s*=.*\n?", "", match.group(2), flags=re.MULTILINE)
    trailing = body[len(body.rstrip("\n")):]
    body = body.rstrip("\n") + "\n" + line + (trailing[1:] if trailing else "")
    return text[:match.start(2)] + body + text[match.end(2):]
