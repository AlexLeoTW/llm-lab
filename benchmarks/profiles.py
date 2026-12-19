"""Load benchmark profiles and resolve aliases for the setup scripts."""

import argparse
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent


def load_profile(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", name):
        raise ValueError("Invalid profile name")
    path = ROOT / "benchmarks" / "profiles" / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"Unknown profile {name!r}")
    profile = json.loads(path.read_text(encoding="utf-8"))
    for alias, tag in profile["models"].items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", alias):
            raise ValueError(f"Invalid model alias {alias!r} in {path.name}")
        if not tag or any(char.isspace() for char in tag) or tag.startswith("-"):
            raise ValueError(f"Invalid Ollama tag for {alias!r} in {path.name}")
    return profile


def select_models(profile, aliases):
    models = profile["models"]
    aliases = dict.fromkeys(aliases or models)
    unknown = aliases.keys() - models.keys()
    if unknown:
        raise ValueError(f"Unknown model aliases: {', '.join(sorted(unknown))}")
    return {alias: models[alias] for alias in aliases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("aliases", nargs="*")
    args = parser.parse_args()
    try:
        profile = load_profile(args.profile)
        models = select_models(profile, args.aliases or profile.get("setup_models"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(*models.values(), sep="\n")


if __name__ == "__main__":
    main()
