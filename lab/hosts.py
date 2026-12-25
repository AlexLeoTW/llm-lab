"""The machines that serve models: hosts/<id>.toml.

  name              as recorded in run.json; the file is named after it in lowercase
  hardware          one line for people
  model_memory_gib  memory a model may use, the default budget of `lab quants` (optional)
"""

from __future__ import annotations

from dataclasses import dataclass
import tomllib

from . import config
from .model import ConfigError
from .paths import ROOT

DIR = ROOT / "hosts"


@dataclass(frozen=True)
class Host:
    id: str
    name: str
    hardware: str = ""
    model_memory_gib: float | None = None


def load() -> dict[str, Host]:
    found = {}
    for path in sorted(DIR.glob("*.toml")):
        try:
            host = Host(id=path.stem, **tomllib.loads(path.read_text(encoding="utf-8")))
        except (TypeError, tomllib.TOMLDecodeError) as error:
            raise ConfigError(f"{path}: {error}") from error
        if host.name.casefold() != host.id:
            raise ConfigError(f"{path}: the file must be named {host.name.casefold()}.toml, after its host")
        found[host.id] = host
    return found


def get(host_id: str) -> Host:
    known = load()
    if host_id.casefold() not in known:
        raise ConfigError(f"unknown host {host_id!r}. Known: {', '.join(known) or 'none'} (hosts/*.toml)")
    return known[host_id.casefold()]


def current() -> Host | None:
    """This machine, or None when it is not a declared host, such as a laptop."""
    return load().get(config.host_name().casefold())
