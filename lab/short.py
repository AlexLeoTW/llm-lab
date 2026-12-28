"""Read and check session titles and step captions the way Oh My Pi (OMP) reads them.

Ported from OMP v19.8.14: title-generator.ts, tiny/text.ts, step-summarizer.ts, and caption.ts
(MIT, see cases/omp/LICENSE). Its casing repair and path shortening are left out, because neither
changes a grade.
"""

from __future__ import annotations

import json
import re

from .cases.tiny import TITLE_SYSTEM

ASKED_WORDS = {"title": (3, 6), "caption": (1, 12)}  # what the prompts ask for; OMP shows longer ones
CAPTION_CHARS = 120  # OMP cuts a longer caption
HAN = re.compile(r"[\u3400-\u9fff]")
HAN_PER_WORD = 2  # Chinese has no spaces; two characters make a typical word

THINK_BLOCK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>|```(?:thinking|reasoning)\b.*?```", re.DOTALL | re.IGNORECASE)
THINK_TAG = re.compile(r"</?(?:think|thinking|reasoning)>", re.IGNORECASE)
MARKED = re.compile(r"<title>(.*?)</title>|<title\s*/>|<title>\s*$", re.DOTALL | re.IGNORECASE)
PREAMBLE = re.compile(r"[ \t]*(?:(?:here(?:['’]s| is)[ \t]+(?:a|the|my)[ \t]+)|my[ \t]+)?(?:thinking|thought|reasoning)"
                      r"[ \t]+process[ \t]*:?[ \t]*(?:\r?\n|$)", re.IGNORECASE)
EXAMPLES = {title.strip().lower() for title in re.findall(r"<title>([^<\n]+)</title>", TITLE_SYSTEM)}
EMPHASIS = re.compile(r"(?<![\w*/.\\])(\*{1,3})(?![\s*])([^\n]*?[^\s*])\1(?![\w*/]|\.\S)")

NONE = object()  # the model declined to name the session


def leaked(response: dict) -> bool:
    """Whether reasoning came back although thinking was off."""
    message = response.get("message") or {}
    return bool((message.get("thinking") or "").strip() or THINK_TAG.search(message.get("content") or ""))


def unquote(text: str) -> str:
    return re.sub(r"^[\"']|[\"']$", "", text.strip()).strip()


def is_none(text: str) -> bool:
    return re.sub(r"[.!?]$", "", unquote(text)).strip().lower() == "none"


def read_title(content: str):
    """The title OMP would show, NONE if the model declined, or None if OMP discards the reply."""
    visible = THINK_BLOCK.sub("", content)
    if marked := MARKED.search(visible):
        text = (marked[1] or "").strip()
        if not text and marked[0].lower().strip() != "<title>":
            return NONE
    else:
        text = re.sub(r"</?title>", "", visible, flags=re.IGNORECASE).strip()
        if PREAMBLE.match(text):
            return None
    bare = re.sub(r"```$", "", re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)).strip()
    if bare.startswith("{"):
        try:
            value = json.loads(bare)
            text = value["title"].strip() if isinstance(value, dict) and isinstance(value.get("title"), str) else text
        except ValueError:
            pass
    if is_none(text):
        return NONE
    lines = text.strip().splitlines()
    title = re.sub(r"[.!?]$", "", unquote(lines[0])).strip() if lines else ""
    if is_none(title):
        return NONE
    words = re.findall(r"[^\W_]+", title)
    if not words or len(title) > 80 or len(words) > 12 or re.search(r"<\|[^|<>]*\|>", title) or title.lower() in EXAMPLES:
        return None
    return title


def read_caption(content: str) -> str | None:
    """The caption OMP would show: the first line that is not empty, without its markup."""
    plain = re.sub(r"`([^`\n]*)`", r"\1", EMPHASIS.sub(r"\2", content))
    line = next((text.strip() for text in plain.splitlines() if text.strip()), "")
    line = re.sub(r"^(?:[-*•>#]+(?:\s+|$))+", "", line)
    line = re.sub(r"^(?:summary|caption)\s*:\s*", "", line, flags=re.IGNORECASE)
    end = r"\s*(?<!\.)\.?\s*$"
    line = re.sub(end, "", re.sub(r"^[\"'`“”‘’]+|[\"'`“”‘’]+$", "", re.sub(end, "", line)))
    return " ".join(line.split()) or None


def word_count(text: str) -> int:
    han = len(HAN.findall(text))
    words = [word for word in HAN.sub(" ", text).split() if re.search(r"\w", word)]  # a lone dash is not a word
    return len(words) + -(-han // HAN_PER_WORD)


def matches(text: str, must: list[str]) -> bool:
    text = text.lower().replace("’", "'")
    return all(any(option.lower() in text for option in group.split("|")) for group in must)


def grade(trial: dict, response: dict) -> str:
    """An outcome from grading.OUTCOMES. Only a caption that OMP would cut is misformatted.

    OMP shows what it can read of a reply that hit the output limit, so only an unreadable one is truncated.
    """
    content = response.get("message", {}).get("content") or ""
    expected = trial["expected"]
    unreadable = "truncated" if response.get("done_reason") == "length" else "malformed"
    if trial["kind"] == "title":
        title = read_title(content)
        if expected.get("none"):
            return "passed" if title is NONE else unreadable if title is None else "incorrect"
        if title is None:
            return unreadable
        if title is NONE or not matches(title, expected["must"]):
            return "incorrect"
        return "passed"
    caption = read_caption(content)
    if caption is None:
        return unreadable
    false = any(re.search(pattern, caption, re.IGNORECASE) for pattern in expected["never"])
    if false or not matches(caption, expected["must"]):
        return "incorrect"
    return "passed" if len(caption) <= CAPTION_CHARS else "misformatted"


def off_length(trial: dict, response: dict) -> bool:
    """Whether the shown title or caption has more or fewer words than the prompt asks for."""
    content = response.get("message", {}).get("content") or ""
    shown = read_title(content) if trial["kind"] == "title" else read_caption(content)
    low, high = ASKED_WORDS[trial["kind"]]
    return isinstance(shown, str) and not low <= word_count(shown) <= high
