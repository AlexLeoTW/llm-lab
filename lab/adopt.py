"""Scaffold an upstream update as a new candidate, beside the build that was benchmarked.

`lab updates` reports that upstream changed; `lab adopt` turns that into files:

  candidates/<new>/setup.sh, Modelfile   the old candidate's, at the new revision and shard count
  [candidates.<new>]                     the old section with a new tag and import folder, no pin
  [suites.update-<new>]                  old against new, with the blocks of an existing suite

Only hf_download candidates can be adopted: their old revision stays installable, so
both builds run side by side in one fresh run. A pull of hf.co/… or an Ollama library
tag would overwrite the old weights under the same name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
import re
import tomllib

from . import updates
from .model import ALIAS, Family

BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
SHARD_COUNT = re.compile(r"-of-(\d{5})")


class AdoptError(ValueError):
    pass


@dataclass
class Plan:
    family: str
    old: str
    new: str
    tag: str
    revision: str
    suite: str
    files: dict[str, str] = field(default_factory=dict)  # path relative to the family folder -> content
    toml: str = ""  # appended to model.toml
    detail: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{toml_key(k)} = {toml_value(v)}" for k, v in value.items()) + " }"
    raise AdoptError(f"cannot write {value!r} to TOML")


def toml_key(key: str) -> str:
    return key if BARE_KEY.fullmatch(key) else toml_value(key)


def section(text: str, header: str) -> str:
    """The body of [header] in model.toml, up to the next table."""
    match = re.search(rf"^\[{re.escape(header)}\]\n((?:(?!\[).*\n?)*)", text, re.MULTILINE)
    if not match:
        raise AdoptError(f"model.toml has no [{header}] section")
    return match.group(1)


def plan(family: Family, alias: str, new: str | None = None, suite: str | None = None) -> Plan:
    old = family.pick([alias])[0]
    source = updates.script_source(old)
    if source is None:
        raise AdoptError(f"{alias}: setup.sh has no hf_download or pull line")
    if source[0] == "pull":
        why = (f"{alias} pulls {source[1][0]}, and pulling the update would replace the benchmarked weights "
               "under the same tag, so the two builds cannot be benchmarked side by side.")
        if source[1][0].startswith("hf.co/"):
            raise AdoptError(why + " Move it to hf_download at the revision benchmarked first "
                             "(as flint-1.1 candidates/q8 does), then adopt.")
        raise AdoptError(why + " Library tags have no revisions to pin. To compare, keep the benchmarked "
                         f"weights first (ollama cp {source[1][0]} <family>:<alias>-benchmarked), add that tag "
                         "as a candidate, and only then pull the update.")
    (check,) = updates.run(family, [alias])
    if check.status != "updated":
        raise AdoptError(f"{alias} has no upstream update to adopt ({check.status}: {check.detail})")
    repo, revision, include = source[1]
    head = updates.main_sha(repo)
    loose = updates.SHARDS.sub("-of-*", include)
    files = sorted(p for p in updates.tree(repo, head) if fnmatch(p, loose))
    counts = {m.group(1) for p in files if (m := SHARD_COUNT.search(p))}
    if len(counts) > 1:
        raise AdoptError(f"main mixes shard counts for {loose!r}: {', '.join(sorted(counts))}")
    count = counts.pop() if counts else None

    short = head[:6]
    new = new or f"{alias}-{short}"
    if not ALIAS.fullmatch(new):
        raise AdoptError(f"invalid candidate alias {new!r}")
    if new in family.candidates:
        raise AdoptError(f"{family.name} already has a candidate {new!r}")
    tag = f"{old.tag}-{short}"
    base = family.suite(suite)

    def rewrite(text: str) -> str:
        text = text.replace(revision, head).replace(old.tag, tag)
        return SHARD_COUNT.sub(f"-of-{count}", text) if count else text

    result = Plan(family.name, alias, new, tag, head, f"update-{new}", detail=check.detail)
    for path in sorted(p for p in old.path.iterdir() if p.is_file()):
        text = rewrite(path.read_text())
        if path.name == "setup.sh":
            # A fresh header: the old comment describes the old revision and shard count.
            lines = text.splitlines(keepends=True)
            body = [line for line in lines[1:] if not line.startswith("#")]
            header = (f"# {old.label} at revision {head}, adopted from candidate {alias} by lab adopt.\n"
                      f"# Downloads {len(files)} file(s) into ollama_data/imports at that revision.\n")
            text = lines[0] + header + "".join(body)
        result.files[f"candidates/{new}/{path.name}"] = text

    toml_text = (family.path / "model.toml").read_text()
    body = [line for line in section(toml_text, f"candidates.{alias}").rstrip("\n").splitlines()
            if not re.match(r"(weights|default|label)\s*=", line) and not line.startswith("#")]
    raw = tomllib.loads(toml_text)
    suite_raw = raw["suites"][base.name]
    suite_lines = [f"description = {toml_value(f'{alias} against {new} (upstream revision {short}), with the blocks of {base.name}.')}",
                   f"candidates = {toml_value([alias, new])}"]
    if "think" in suite_raw:
        suite_lines.append(f"think = {toml_value(suite_raw['think'])}")
    suite_lines += ["blocks = [", *[f"  {toml_value(b)}," for b in suite_raw["blocks"]], "]"]
    result.toml = "\n".join([
        "", f"# Adopted by lab adopt from {alias}: upstream revision {head}. Not pinned until picked.",
        f"[candidates.{new}]", *[rewrite(line) for line in body],
        f"label = {toml_value(f'{old.label} @ {short}')}",
        "", f"[suites.update-{new}]", *suite_lines, ""])
    return result
