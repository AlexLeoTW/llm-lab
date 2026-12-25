"""Write new model folders, candidate scripts, and served tags from templates.

Generated files look exactly like hand-written ones: a few readable lines on
top of scripts/lib.sh. Review them before running `lab setup --yes`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from .model import ALIAS, NAME, ConfigError, Family

HEADER = """#!/usr/bin/env bash
# {comment}
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

"""


@dataclass
class CandidateSpec:
    """alias=SOURCE from the command line.

    SOURCE is an Ollama library tag (flint-1.1:40b-a2b-q4_K_M) or a Hugging Face
    GGUF (hf.co/org/repo:QUANT). With a renderer/parser, a Hugging Face GGUF is
    rebuilt as <family>-bench:<alias> with Ollama's native chat handling.
    """

    alias: str
    source: str
    label: str | None = None

    @classmethod
    def parse(cls, text: str) -> CandidateSpec:
        alias, sep, source = text.partition("=")
        if not sep or not ALIAS.fullmatch(alias) or not source or any(ch.isspace() for ch in source):
            raise ConfigError(f"candidate must be alias=SOURCE (alias like q4 or ud8), got {text!r}")
        return cls(alias, source)


def toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def candidate_files(family: str, spec: CandidateSpec, renderer: str | None, parser: str | None) -> tuple[str, dict]:
    """Return (tag, {relative path: content}) for one candidate."""
    source = spec.source.removeprefix("ollama:")
    is_hf = source.startswith("hf.co/")
    files = {}
    if is_hf and (renderer or parser):
        tag = f"{family}-bench:{spec.alias}"
        lines = ["# Appended after the FROM lines of the source tag (see create_from in scripts/lib.sh).",
                 "TEMPLATE {{ .Prompt }}"]
        lines += [f"RENDERER {renderer}"] if renderer else []
        lines += [f"PARSER {parser}"] if parser else []
        files["Modelfile"] = "\n".join(lines) + "\n"
        body = f'already_installed {tag} && exit 0\n\npull {source}\ncreate_from {tag} {source} "$here/Modelfile"\n'
        comment = f"{spec.label or spec.alias} from {source}, rebuilt with Ollama's native chat handling."
    else:
        tag = source
        body = f"pull {source}\n"
        where = "Hugging Face" if is_hf else "the Ollama library"
        comment = f"{spec.label or spec.alias} from {where}."
    files["setup.sh"] = HEADER.format(comment=comment) + body
    return tag, files


def new_family(name: str, summary: str, specs: list[CandidateSpec], renderer: str | None, parser: str | None,
               think: str, tools: bool) -> dict[str, str]:
    """All files of a new models/<name>/ folder, keyed by path relative to it."""
    if not NAME.fullmatch(name):
        raise ConfigError(f"invalid family name {name!r}: use lowercase letters, digits, dots, and hyphens")
    if not specs:
        raise ConfigError("give at least one --candidate alias=SOURCE")
    aliases = [s.alias for s in specs]
    if len(set(aliases)) != len(aliases):
        raise ConfigError("candidate aliases must be unique")
    capabilities = ["completion"] + (["tools"] if tools else []) + (["thinking"] if think not in ("auto", "off") else [])
    expect = [f"capabilities = {json.dumps(capabilities)}"]
    expect += [f"renderer = {toml_str(renderer)}"] if renderer else []
    expect += [f"parser = {toml_str(parser)}"] if parser else []
    files: dict[str, str] = {}
    candidate_toml = []
    for spec in specs:
        tag, cfiles = candidate_files(name, spec, renderer, parser)
        for filename, content in cfiles.items():
            files[f"candidates/{spec.alias}/{filename}"] = content
        candidate_toml.append(f"[candidates.{spec.alias}]\ntag = {toml_str(tag)}\nlabel = {toml_str(spec.label or spec.alias)}\n"
                              f"source = {toml_str(spec.source)}\ndefault = true\n")
    all_aliases = json.dumps(aliases)
    checks = '["coding-answer", "tool-call"]' if tools else '"coding-answer"'
    # chat-quick includes a tool-selection case, so it needs native tool calling.
    chat = '  { cases = "chat-quick", contexts = [32768], output = 4096 },\n' if tools else ""
    files["model.toml"] = f"""family = {toml_str(name)}
summary = {toml_str(summary)}
default_suite = "screen"
think = {toml_str(think)}

# Preflight requires these from Ollama's /api/show for every candidate.
[expect]
{chr(10).join(expect)}

# Sent with every request. Use the model card's recommended values.
[sampling]
temperature = 0
seed = 42

{chr(10).join(candidate_toml)}
[suites.smoke]
description = "One candidate, smallest settings: checks capture and grading end to end."
candidates = [{toml_str(aliases[0])}]
blocks = [
  {{ cases = "throughput", contexts = [8192], output = 128 }},
  {{ cases = {checks}, contexts = [8192], output = 4096 }},
]

[suites.screen]
description = "Every candidate at 8K and 32K, plus graded checks."
candidates = {all_aliases}
blocks = [
  {{ cases = "throughput", contexts = [8192, 32768], repeats = 2, output = 512 }},
  {{ cases = {checks}, contexts = [8192], output = 4096 }},
{chat}]

[suites.long]
description = "Finalists at the long contexts an agent needs. Trim the candidate list after the screen."
candidates = {all_aliases}
blocks = [
  {{ cases = "throughput", contexts = [131072, 262144], repeats = 2, output = 1024 }},
  {{ cases = "retrieval", contexts = [262144], output = 8192 }},
]
"""
    return files


PARAM = re.compile(r"^PARAMETER\s+(\S+)\s+(.+?)\s*$", re.MULTILINE)


def modelfile_params(text: str) -> list[tuple[str, str]]:
    """PARAMETER lines in order; a key such as stop may repeat."""
    return PARAM.findall(text)


def serve_params(current: list[tuple[str, str]], overrides: dict[str, str]) -> list[tuple[str, str]]:
    """The current parameters with each override in place of its key; new keys go last."""
    result, done = [], set()
    for key, value in current:
        if key in overrides:
            if key not in done:
                result.append((key, overrides[key]))
                done.add(key)
        else:
            result.append((key, value))
    return result + [(k, v) for k, v in overrides.items() if k not in done]


def serve_files(family: Family, candidate: str, name: str, tag: str,
                params: list[tuple[str, str]]) -> dict[str, str]:
    base = family.candidates[candidate]
    lines = [f"FROM {base.tag}"] + [f"PARAMETER {key} {value}" for key, value in params]
    summary = ", ".join(f"{k} {v}" for k, v in params)
    setup = HEADER.format(comment=f"{name} tag on top of the {candidate} candidate: {summary}.")
    setup += f'"$here/../../candidates/{candidate}/setup.sh"\ncreate {tag} "$here/Modelfile"\n'
    return {"Modelfile": "\n".join(lines) + "\n", "setup.sh": setup}


def serve_toml(name: str, tag: str, candidate: str, host: str, use: str) -> str:
    return (f"\n[serve.{name}]\ntag = {toml_str(tag)}\ncandidate = {toml_str(candidate)}\n"
            f"host = {toml_str(host)}\nuse = {toml_str(use)}\n")


def write_files(root: Path, files: dict[str, str]) -> list[Path]:
    written = []
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        if path.name == "setup.sh":
            path.chmod(0o755)
        written.append(path)
    return written
