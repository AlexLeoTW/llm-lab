"""Load and validate a model family folder: models/<family>/model.toml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import tomllib

from . import cases
from .paths import MODELS

NAME = re.compile(r"[a-z0-9][a-z0-9.-]*")
ALIAS = re.compile(r"[a-z0-9][a-z0-9-]*")
WEIGHT = re.compile(r"sha256:[0-9a-f]{64}")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Expect:
    """What preflight requires from Ollama's /api/show for a model."""

    renderer: str | None = None
    parser: str | None = None
    capabilities: tuple[str, ...] = ()

    @classmethod
    def parse(cls, data: dict, base: Expect | None = None) -> Expect:
        base = base or cls()
        unknown = data.keys() - {"renderer", "parser", "capabilities"}
        if unknown:
            raise ConfigError(f"unknown expect keys: {', '.join(sorted(unknown))}")
        return cls(
            renderer=data.get("renderer", base.renderer),
            parser=data.get("parser", base.parser),
            capabilities=tuple(data.get("capabilities", base.capabilities)),
        )


@dataclass(frozen=True)
class Candidate:
    alias: str
    tag: str
    label: str
    expect: Expect
    default: bool
    source: str | None
    path: Path
    imports: tuple[str, ...] = ()  # dirs under ollama_data the setup creates
    weights: tuple[str, ...] = ()  # pinned weight (and projector) blob digests, written by lab pin

    @property
    def setup_script(self) -> Path:
        return self.path / "setup.sh"


@dataclass(frozen=True)
class Block:
    """One group of trials: a case set at one or more context sizes."""

    cases: tuple[str, ...]
    contexts: tuple[int, ...]
    output: int
    repeats: int = 1
    options: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Suite:
    name: str
    description: str
    candidates: tuple[str, ...]
    blocks: tuple[Block, ...]
    think: str

    @property
    def max_context(self) -> int:
        return max(context for block in self.blocks for context in block.contexts)


@dataclass(frozen=True)
class Serve:
    """A tuned tag that stays installed for daily use, e.g. *-agent."""

    name: str
    tag: str
    candidate: str
    host: str  # id of the machine that serves it: hosts/<id>.toml
    use: str
    path: Path

    @property
    def setup_script(self) -> Path:
        return self.path / "setup.sh"


@dataclass(frozen=True)
class Family:
    name: str
    summary: str
    path: Path
    sampling: dict
    candidates: dict[str, Candidate]
    suites: dict[str, Suite]
    serve: dict[str, Serve]
    default_suite: str | None
    summary_runs: tuple[str, ...] = ()  # runs that feed the report's headline comparison; empty = all

    def pick(self, aliases) -> list[Candidate]:
        unknown = [alias for alias in aliases if alias not in self.candidates]
        if unknown:
            raise ConfigError(
                f"unknown candidates for {self.name}: {', '.join(unknown)}. "
                f"Choose from: {', '.join(self.candidates)}"
            )
        return [self.candidates[alias] for alias in dict.fromkeys(aliases)]

    @property
    def default_candidates(self) -> list[Candidate]:
        return [c for c in self.candidates.values() if c.default] or list(self.candidates.values())

    def suite(self, name: str | None) -> Suite:
        name = name or self.default_suite
        if name not in self.suites:
            raise ConfigError(f"choose a suite for {self.name}: {', '.join(self.suites)}")
        return self.suites[name]


def families() -> list[str]:
    return sorted(p.name for p in MODELS.iterdir() if (p / "model.toml").is_file()) if MODELS.is_dir() else []


def load(name: str, root: Path | None = None) -> Family:
    root = root or MODELS
    if not NAME.fullmatch(name):
        raise ConfigError(f"invalid family name {name!r}")
    path = root / name
    toml = path / "model.toml"
    if not toml.is_file():
        known = ", ".join(families()) or "none yet"
        raise ConfigError(f"unknown family {name!r}. Known: {known}")
    try:
        data = tomllib.loads(toml.read_text(encoding="utf-8"))
        return _parse(name, path, data)
    except (KeyError, TypeError) as error:
        raise ConfigError(f"{toml}: missing or invalid field {error}") from error
    except (tomllib.TOMLDecodeError, ConfigError) as error:
        raise ConfigError(f"{toml}: {error}") from error


def _parse(name: str, path: Path, data: dict) -> Family:
    if data.get("family") != name:
        raise ConfigError(f"family must equal the folder name {name!r}")
    expect = Expect.parse(data.get("expect", {}))
    think = data.get("think", "auto")

    candidates = {}
    for alias, item in data["candidates"].items():
        if not ALIAS.fullmatch(alias):
            raise ConfigError(f"invalid candidate alias {alias!r}")
        tag = item["tag"]
        if not tag or any(ch.isspace() for ch in tag) or tag.startswith("-"):
            raise ConfigError(f"invalid Ollama tag for {alias!r}")
        weights = tuple(item.get("weights", ()))
        bad = [w for w in weights if not isinstance(w, str) or not WEIGHT.fullmatch(w)]
        if bad:
            raise ConfigError(f"candidate {alias!r}: weights must be sha256:<64 hex> digests, got {bad[0]!r}")
        candidates[alias] = Candidate(
            alias=alias,
            tag=tag,
            label=item.get("label", alias),
            expect=Expect.parse(item.get("expect", {}), expect),
            default=item.get("default", False),
            source=item.get("source"),
            path=path / "candidates" / alias,
            imports=tuple(item.get("imports", ())),
            weights=weights,
        )

    suites = {}
    for suite_name, item in data.get("suites", {}).items():
        members = tuple(item["candidates"])
        missing = [alias for alias in members if alias not in candidates]
        if missing:
            raise ConfigError(f"suite {suite_name!r} names unknown candidates: {', '.join(missing)}")
        blocks = []
        for raw in item["blocks"]:
            names = (raw["cases"],) if isinstance(raw["cases"], str) else tuple(raw["cases"])
            for case_set in names:
                if case_set not in cases.SETS:
                    raise ConfigError(
                        f"suite {suite_name!r}: unknown case set {case_set!r}. "
                        f"Available: {', '.join(cases.SETS)}"
                    )
            blocks.append(Block(
                cases=names,
                contexts=tuple(raw["contexts"]),
                output=raw["output"],
                repeats=raw.get("repeats", 1),
                options=raw.get("options", {}),
                params=raw.get("params", {}),
            ))
        if not blocks:
            raise ConfigError(f"suite {suite_name!r} has no blocks")
        suites[suite_name] = Suite(
            name=suite_name,
            description=item.get("description", ""),
            candidates=members,
            blocks=tuple(blocks),
            think=item.get("think", think),
        )

    serve = {}
    for serve_name, item in data.get("serve", {}).items():
        if item["candidate"] not in candidates:
            raise ConfigError(f"serve {serve_name!r} names unknown candidate {item['candidate']!r}")
        serve[serve_name] = Serve(
            name=serve_name,
            tag=item["tag"],
            candidate=item["candidate"],
            host=item["host"],
            use=item.get("use", ""),
            path=path / "serve" / serve_name,
        )

    default_suite = data.get("default_suite")
    if default_suite is not None and default_suite not in suites:
        raise ConfigError(f"default_suite {default_suite!r} is not defined")
    return Family(
        name=name,
        summary=data.get("summary", ""),
        path=path,
        sampling=data.get("sampling", {}),
        candidates=candidates,
        suites=suites,
        serve=serve,
        default_suite=default_suite,
        summary_runs=tuple(data.get("report", {}).get("summary_runs", ())),
    )
