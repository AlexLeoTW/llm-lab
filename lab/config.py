"""This machine's settings, from the git-ignored lab.local.toml.

  host         name recorded as the Ollama host (default: the system hostname)
  private      strings that must never be published, such as a domain: `lab publish`
               refuses a run that contains one
  compose_dir  folder of the Compose project that runs Ollama; relative paths
               start at the repository root. Default: the repository that holds
               this one as a submodule, if it has a Compose file, else this one

`python3 -m lab.config` prints compose_dir for scripts/lib.sh.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
import subprocess
import sys
import tomllib

from .paths import ROOT

FILE = "lab.local.toml"
COMPOSE_FILES = ("compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml")


class LocalConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Local:
    host: str
    compose_dir: Path

    @property
    def data_dir(self) -> Path:
        """What the Ollama container sees as /root/.ollama."""
        return self.compose_dir / "ollama_data"


def has_compose(folder: Path) -> bool:
    return any((folder / name).is_file() for name in COMPOSE_FILES)


def default_compose_dir(root: Path) -> Path:
    """The repository that holds root as a submodule, if it has a Compose file; else root."""
    try:
        parent = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-superproject-working-tree"],
                                capture_output=True, text=True, timeout=5, check=True).stdout.rstrip("\n")
    except (OSError, subprocess.SubprocessError):
        return root
    return Path(parent) if parent and has_compose(Path(parent)) else root


def read(root: Path) -> dict:
    path = root / FILE
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise LocalConfigError(f"{path}: {error}") from error
    unknown = data.keys() - {"host", "compose_dir", "private"}
    if unknown:
        raise LocalConfigError(f"{path}: unknown keys: {', '.join(sorted(unknown))}")
    private = data.get("private", [])
    if not isinstance(private, list) or not all(isinstance(p, str) and p.strip() for p in private):
        raise LocalConfigError(f"{path}: private must be a list of non-empty strings")
    for key, value in ((k, v) for k, v in data.items() if k != "private"):
        if not isinstance(value, str) or not value.strip():
            raise LocalConfigError(f"{path}: {key} must be a non-empty string")
    return data


def host_name(root: Path = ROOT) -> str:
    return read(root).get("host") or platform.node()


def private_strings(root: Path = ROOT) -> list[str]:
    return read(root).get("private", [])


def load(root: Path = ROOT) -> Local:
    data = read(root)
    if "compose_dir" in data:
        compose_dir = (root / Path(data["compose_dir"]).expanduser()).resolve()
        if not has_compose(compose_dir):
            raise LocalConfigError(f"{root / FILE}: no Compose file in compose_dir {compose_dir}")
    else:
        compose_dir = default_compose_dir(root)
    return Local(host_name(root), compose_dir)


if __name__ == "__main__":
    try:
        print(load().compose_dir)
    except LocalConfigError as error:
        sys.exit(f"lab: {error}")
