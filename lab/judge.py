"""Ask a language model to score translations, through Oh My Pi in headless mode (`omp -p`).

The judge sees what the review page shows: letters, never model names. Each scene is one request.
Replies are kept in reviews/judges/ (git-ignored), so a run that stops halfway goes on from there.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

from .cases import translate

WORKERS = 4
TIMEOUT = 900  # seconds for one scene

SYSTEM = """You are a strict professional translation editor, native in Traditional Chinese as used in Taiwan, Japanese, and American English. You score fan translations line by line."""

PROMPT = """Several translators, shown as letters, translated the same scene from {source} into {target}. Score every line of every translator:

1 unusable: wrong meaning, nonsense, or the wrong language or script
2 poor: a serious mistake, or so unnatural that it must be rewritten
3 usable after editing: the meaning is there, but it is stiff, slightly off, or in the wrong register
4 good: right and natural, small things to polish
5 publishable as it is

- Judge the meaning in the scene, the naturalness for a native reader in {target}, each speaker's voice, and local wording.
- Idioms, slang, and jokes must work in the target language. Follow the glossary.
- Use the whole scale, and score each line on its own. Do not reward length or literalness, or prefer a letter for its position.
- Ignore a speaker name or label in front of a line. Another check covers that.
- Add a note, in English and at most 15 words, for every line you score 1 or 2: what is wrong.

{context}

Source lines, with speakers where there are any:
{lines}

Translations, one list per translator in the order of the source lines:
{versions}

Reply with one JSON object and nothing else. Each list has {count} whole numbers, one per line:
{{"scores": {{{shape}}}, "notes": {{"A3": "note for line 3 of translator A"}}}}"""


class JudgeError(ValueError):
    pass


def prompt(item: dict) -> str:
    """One scene as review.items gives it."""
    return PROMPT.format(source=translate.LANGUAGES[item["source"]], target=translate.LANGUAGES[item["target"]],
                         context=item["context"], lines="\n".join(f"[{n}] {line}" for n, line in enumerate(item["script"], 1)),
                         versions=json.dumps(item["versions"], ensure_ascii=False, indent=1), count=len(item["lines"]),
                         shape=", ".join(f'"{letter}": [...]' for letter in item["versions"]))


def parse(text: str, item: dict) -> dict:
    """The scores by letter and the notes by letter and line of one reply."""
    try:
        reply = json.loads(text[text.index("{"):text.rindex("}") + 1])
        scores, notes = reply["scores"], reply.get("notes") or {}
        if set(scores) != set(item["versions"]) or any(
                len(s) != len(item["lines"]) or any(type(n) is not int or not 1 <= n <= 5 for n in s) for s in scores.values()):
            raise ValueError("wrong letters, line count, or scores")
        found: dict[str, dict[str, str]] = {}
        for place, note in notes.items():
            letter, line = place[:1], place[1:]
            if letter in scores and line.isdigit() and 1 <= int(line) <= len(item["lines"]):
                found.setdefault(letter, {})[line] = str(note)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise JudgeError(f"{item['id']}: unreadable reply ({error})") from error
    return {"scores": scores, "notes": found}


def ask(model: str, text: str) -> str:
    with tempfile.TemporaryDirectory() as folder:  # nothing of this project is in reach
        done = subprocess.run(
            ["omp", "-p", "--model", model, "--thinking", "high", "--no-tools", "--no-session", "--no-skills", "--no-rules",
             "--no-context-files", "--no-extensions", "--no-title", "--cwd", folder, "--system-prompt", SYSTEM, text],
            capture_output=True, text=True, timeout=TIMEOUT, stdin=subprocess.DEVNULL, cwd=folder)
    if done.returncode:
        raise JudgeError(f"omp failed: {(done.stderr or done.stdout).strip()[-300:]}")
    return done.stdout


def run(model: str, items: list[dict], folder: Path, log=print) -> dict:
    """The scores of every scene, in the form of a saved ratings file."""
    folder.mkdir(parents=True, exist_ok=True)

    def one(item: dict) -> dict | JudgeError:
        saved, text = folder / f"{item['id']}.json", prompt(item)
        if saved.is_file() and (old := json.loads(saved.read_text(encoding="utf-8")))["prompt"] == text:
            return old["result"]
        for attempt in (1, 2):
            try:
                result = parse(ask(model, text), item)
                break
            except (JudgeError, subprocess.TimeoutExpired) as error:
                if attempt == 2:
                    log(f"{model}: {item['id']} failed")
                    return JudgeError(str(error))
        saved.write_text(json.dumps({"prompt": text, "result": result}, ensure_ascii=False), encoding="utf-8")
        log(f"{model}: {item['id']}")
        return result

    with ThreadPoolExecutor(WORKERS) as pool:
        results = dict(zip([i["id"] for i in items], pool.map(one, items)))
    if failed := [r for r in results.values() if isinstance(r, JudgeError)]:
        raise JudgeError(f"{len(failed)} of {len(items)} scenes failed, run the command again to retry them. First: {failed[0]}")
    return {"ratings": {t: r["scores"] for t, r in results.items()}, "notes": {t: r["notes"] for t, r in results.items() if r["notes"]}}
