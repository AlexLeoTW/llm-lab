"""Fan-translation scenes between Traditional Chinese (Taiwan), Japanese, and English.

scenes.toml holds the scenes and what a right translation must contain. Every scene is sent whole,
with a glossary, once per target language. Once a run is published, never change a scene's input in
place: add a scene with a new id. Checks may be corrected after reading replies, and saved runs are
then graded by the corrected ones (see `labels`).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
import re
import tomllib

from . import Case, case_set

LANGUAGES = {"zh": "Traditional Chinese as used in Taiwan (zh-TW)", "ja": "Japanese (ja-JP)",
             "en": "American English (en-US)"}
MEDIA = {"manga": "manga", "subtitle": "subtitles", "novel": "novel", "game": "game text"}
# Two lines of 40, 13, and 16 characters, close to what streaming services allow.
SUBTITLE_LIMIT = {"en": 80, "ja": 26, "zh": 32}
TAG = re.compile(r"\{\w+\}|</?[a-z]+(?:=\w+)?>|\\n")  # {player}, <color=red>, and a written-out \n

SYSTEM = """You translate {medium} for fans, from {source} into {target}.

- Write what a native reader would expect to read in published {medium}. Translate the meaning of idioms, slang, and jokes, not their words.
- Keep each speaker's voice, and keep it consistent through the scene.
- Follow the glossary: wherever a line contains a glossary term, its translation must contain the glossary's translation of that term.
- Translate every line, sound effects included.
- Reply with one line per input line, as [number] translation. Leave out the speaker's name. Add no notes and nothing else."""
SUBTITLE_RULE = "\n- Each translated line may have at most {limit} characters, spaces and punctuation included."
GAME_RULE = r"""
- Copy placeholders such as {player}, tags such as <b> and </b>, and \n exactly as they are, at the right place in the sentence."""


@cache
def scenes() -> list[dict]:
    with (Path(__file__).parent / "scenes.toml").open("rb") as file:
        return tomllib.load(file)["scene"]


def split(line: str) -> tuple[str, str]:
    """Speaker and text. Narration has no speaker."""
    speaker, bar, text = line.partition("|")
    return (speaker, text) if bar else ("", line)


def system_prompt(scene: dict, target: str) -> str:
    prompt = SYSTEM.format(medium=MEDIA[scene["medium"]], source=LANGUAGES[scene["source"]], target=LANGUAGES[target])
    if scene["medium"] == "subtitle":
        prompt += SUBTITLE_RULE.format(limit=SUBTITLE_LIMIT[target])
    return prompt + GAME_RULE if scene["medium"] == "game" else prompt


def user_prompt(scene: dict, target: str) -> str:
    source = scene["source"]
    lines = []
    for number, line in enumerate(scene["lines"], 1):
        speaker, text = split(line)
        lines.append(f"[{number}] {speaker}: {text}" if speaker else f"[{number}] {text}")
    return "\n".join([f"Scene: {scene['note']}", "", "Glossary:", *(f"- {term[source]} = {term[target]}" for term in scene["glossary"]),
                      "", "Lines:", *lines])


def expected(scene: dict, target: str) -> dict:
    """Everything the grader needs, so an archived trial can be graded without scenes.toml."""
    return {"medium": scene["medium"], "source": scene["source"], "target": target,
            "lines": [split(line)[1] for line in scene["lines"]],
            "terms": [[term[scene["source"]], term[target]] for term in scene["glossary"]],
            "limit": SUBTITLE_LIMIT[target] if scene["medium"] == "subtitle" else None,
            "checks": scene["to"][target]["checks"]}


@case_set("translate", "Translate 12 scenes (manga, subtitles, novels, games) between zh-TW, ja-JP, and en-US: 24 requests, 4 per direction.")
def translate(context, output, repeat, params):
    return [Case(id=f"{scene['id']}-to-{target}", kind="translation", prompt=user_prompt(scene, target),
                 system=system_prompt(scene, target), answer_format=None, expected=expected(scene, target))
            for scene in scenes() for target in scene["to"]]


@cache
def current_labels() -> dict[tuple[str, str], dict]:
    return {(case.id, case.prompt): case.expected for case in translate(None, None, 1, {})}


def labels(trial: dict) -> dict:
    """Today's checks for a saved trial, or its archived ones if the scene is gone or its input changed."""
    prompt = next(m["content"] for m in trial["payload"]["messages"] if m["role"] == "user")
    return current_labels().get((trial["case"], prompt), trial["expected"])
