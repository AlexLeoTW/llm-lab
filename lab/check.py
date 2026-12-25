"""Static checks of a model family folder. No Ollama calls."""

from __future__ import annotations

import os
from pathlib import Path
import re

from . import hosts
from .model import Family

FROM = re.compile(r"^FROM\s+(\S+)", re.MULTILINE)


def problems(family: Family) -> list[str]:
    found = []
    for c in family.candidates.values():
        found += _script(c.setup_script, c.tag, f"candidate {c.alias}")
        for item in c.imports:
            if not item.startswith("imports/") or ".." in Path(item).parts:
                found.append(f"candidate {c.alias}: import {item!r} must be a path under imports/")
    known = hosts.load()
    if family.role and family.role.host not in known:
        found.append(f"unknown host {family.role.host!r}; use one of: {', '.join(known)}")
    for s in family.serve.values():
        if s.host not in known:
            found.append(f"serve {s.name}: unknown host {s.host!r}; add hosts/{s.host}.toml or use one of: {', '.join(known)}")
        found += _script(s.setup_script, s.tag, f"serve {s.name}")
        base = family.candidates[s.candidate].tag
        modelfile = s.path / "Modelfile"
        if not modelfile.is_file():
            found.append(f"serve {s.name}: missing {_rel(modelfile, family)}")
        elif FROM.findall(modelfile.read_text()) != [base]:
            found.append(f"serve {s.name}: Modelfile must have exactly 'FROM {base}' (candidate {s.candidate})")
        elif "num_ctx" not in modelfile.read_text():
            found.append(f"serve {s.name}: Modelfile sets no num_ctx; agent tags need a long context")
    return [f"{family.name}: {p}" for p in found]


def _script(path: Path, tag: str, what: str) -> list[str]:
    if not path.is_file():
        return [f"{what}: missing {path.relative_to(path.parents[3])}"]
    found = []
    if not os.access(path, os.X_OK):
        found.append(f"{what}: {path.name} is not executable")
    text = path.read_text()
    if tag not in text:
        found.append(f"{what}: setup.sh never mentions its tag {tag}")
    if "$here/Modelfile" in text and not (path.parent / "Modelfile").is_file():
        found.append(f"{what}: setup.sh uses a Modelfile that does not exist")
    return found


def _rel(path: Path, family: Family) -> str:
    return str(path.relative_to(family.path.parent.parent))
