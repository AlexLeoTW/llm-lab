"""Session titles and step captions, asked for the way Oh My Pi (OMP) asks its `tiny` model.

The two system prompts are OMP v19.8.14's own files (MIT, see omp/LICENSE). titles.toml and
captions.toml hold the inputs and what a right answer must contain. Once a run is published, never
change an input in place: add a case with a new id. Labels may be corrected after reading replies,
and saved runs are then graded by the corrected ones (see `labels`).

OMP sends both requests with thinking off and temperature 0. It opens the title reply with
`<title>`, because it does so for every Ollama model.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
import re
import tomllib

from . import Case, case_set

HERE = Path(__file__).parent
TITLE_SYSTEM = (HERE / "omp" / "title-system.md").read_text(encoding="utf-8")
CAPTION_SYSTEM = (HERE / "omp" / "step-summary.md").read_text(encoding="utf-8")
CAPTION_LIMIT_S = 15.0  # OMP then leaves the step without a caption. Titles have no limit.
DIGEST_MAX_CHARS = 6000
ARG_MAX = 120
WHY_MAX = 80


def load(name: str) -> list[dict]:
    with (HERE / name).open("rb") as file:
        return tomllib.load(file)["case"]


def title_message(message: str) -> str:
    message = message.strip()
    if message.startswith("<chat>"):
        return message
    message = re.sub(r"[ \t]+", " ", message)  # OMP collapses spaces, indentation included
    return f"<user>\n{message}\n</user>"


def one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else f"{flat[:limit - 1]}…"


def call_text(call: dict) -> str:
    """One tool call with its result, as OMP's formatSessionHistoryMarkdown writes it."""
    result = call["result"].strip("\n")
    lines = result.count("\n") + 1
    status = f"ok · {lines} line{'s' * (lines != 1)}"
    if call.get("error"):
        status = f"error{status[2:]} — {one_line(result.splitlines()[0], ARG_MAX)}"
    return (f"// {one_line(call['why'], WHY_MAX)}\n→ {call['tool']}({one_line(call['arg'], ARG_MAX)}) ⇒ {status}\n"
            f"Tool result:\n```text\n{result}\n```")


def step_digest(case: dict) -> str:
    digest = "\n".join(["## assistant", "", case["text"].strip(), *map(call_text, case["calls"])])
    return digest if len(digest) <= DIGEST_MAX_CHARS else f"{digest[:DIGEST_MAX_CHARS - 1]}…"


@case_set("omp-title", "Name 41 sessions from their first message, as OMP does; 5 are too vague to name.")
def omp_title(context, output, repeat, params):
    return [Case(id=f"title-{item['id']}", kind="title", prompt=title_message(item["message"]), system=TITLE_SYSTEM,
                 opening="<title>", answer_format=None,
                 expected={"none": True} if item.get("none") else {"must": item["must"]})
            for item in load("titles.toml")]


@case_set("omp-caption", "Caption 29 steps of a coding agent in one line, as OMP does.")
def omp_caption(context, output, repeat, params):
    return [Case(id=f"caption-{item['id']}", kind="caption", prompt=step_digest(item), system=CAPTION_SYSTEM,
                 answer_format=None, expected={"must": item["must"], "never": item.get("never", [])},
                 meta={"limit_s": CAPTION_LIMIT_S})
            for item in load("captions.toml")]


@cache
def current_labels() -> dict[tuple[str, str], dict]:
    cases = [*omp_title(None, None, 1, {}), *omp_caption(None, None, 1, {})]
    return {(case.id, case.prompt): case.expected for case in cases}


def labels(trial: dict) -> dict:
    """Today's labels for a saved trial, or its archived ones if the case is gone or its input changed."""
    prompt = next(m["content"] for m in trial["payload"]["messages"] if m["role"] == "user")
    return current_labels().get((trial["case"], prompt), trial["expected"])
