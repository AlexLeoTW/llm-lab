"""Compare an installed model against what model.toml expects."""

from __future__ import annotations

from .model import Expect
from .ollama import Ollama, OllamaError


def install_problems(api: Ollama, tag: str, expect: Expect, installed: dict | None = None) -> tuple[list[str], dict]:
    """Return (problems, details). details carries digest and /api/show for the record."""
    installed = api.tags() if installed is None else installed
    manifest = installed.get(tag.casefold())
    if manifest is None:
        return [f"{tag} is not installed"], {}
    problems = []
    if manifest.get("remote_model") or manifest.get("remote_host"):
        problems.append(f"{tag} is a remote model; benchmarks need local weights")
    if not manifest.get("digest"):
        problems.append(f"{tag} has no digest")
    try:
        show = api.show(tag)
    except OllamaError as error:
        return problems + [f"{tag}: {error}"], {"manifest": manifest}
    for field in ("renderer", "parser"):
        wanted = getattr(expect, field)
        if wanted is not None and show.get(field) != wanted:
            problems.append(f"{tag}: {field} is {show.get(field)!r}, expected {wanted!r}")
    capabilities = show.get("capabilities") or []
    missing = [c for c in expect.capabilities if c not in capabilities]
    if missing:
        problems.append(f"{tag}: missing capabilities {missing} (has {capabilities})")
    return problems, {"manifest": manifest, "show": show}


def think_problem(show: dict, think) -> str | None:
    """think is the API value (None = model default)."""
    if think is None or isinstance(think, bool):
        return None
    levels = (show.get("thinking") or {}).get("values", [])
    if think not in levels:
        return f"model does not advertise think={think!r}; available: {levels}"
    return None
