"""Refuse to publish a run that shows where it was made: archives are public once pushed.

  private strings   listed under `private` in lab.local.toml, looked for in every file
  network details   a non-loopback Ollama URL, or a non-loopback IP address in the
                    metadata files; prompts and answers may hold made-up addresses
"""

from __future__ import annotations

from ipaddress import ip_address
import json
from pathlib import Path
import re

from .ollama import Ollama

IPV4 = re.compile(r"(?<![\w.-])\d{1,3}(?:\.\d{1,3}){3}(?![\w-]|\.\d)")


def addresses(text: str) -> set[str]:
    found = set()
    for match in IPV4.findall(text):
        try:
            address = ip_address(match)
        except ValueError:
            continue
        if not address.is_loopback and not address.is_unspecified:
            found.add(match)
    return found


def problems(run_dir: Path, private: list[str]) -> list[str]:
    """What must not be published. A private string is not repeated, only counted."""
    found = []
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
        name = path.relative_to(run_dir)
        text = path.read_bytes().decode("utf-8", errors="replace")
        for index, item in enumerate(private, 1):
            if item.casefold() in f"{name}\n{text}".casefold():
                found.append(f"{name}: contains private string {index} of lab.local.toml")
        if path.suffix == ".json":
            found += [f"{name}: contains the IP address {a}" for a in sorted(addresses(text))]
    url = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("ollama_url")
    if url and not Ollama(url).is_local:
        found.append("run.json: records a non-loopback Ollama URL; benchmark on the Ollama host itself")
    return found
