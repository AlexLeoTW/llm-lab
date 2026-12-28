"""Check translated scenes by rule, and count what went wrong by direction and kind of mistake.

Rules catch concrete mistakes: a wrong meaning, a missed glossary term, the wrong script, a broken
tag. They cannot tell a good translation from a stiff one; `lab review` is for that.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re

from .cases import translate
from .short import THINK_BLOCK

KINDS = {"meaning": "Meaning", "term": "Glossary", "locale": "Script and wording", "form": "Form"}
ALL = "all"  # the row over every direction

LINE = re.compile(r"\s*[\[［【]\s*(\d+)[^\]］】]*[\]］】][ \t]*(.*)")
SPEAKER = re.compile(r"[^\s:：][^:：。.!?！？…]{0,15}[:：]")  # a short name before a colon
HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
FULLWIDTH_LATIN = re.compile(r"[Ａ-Ｚａ-ｚ]")
# Simplified characters that Big5 also has, so encoding does not reveal them.
SIMPLIFIED_IN_BIG5 = set("万与么个听机气价优体儿厂圣坏怀惊扰极构洁离种网胜苹触赶适")
CHINESE_ONLY = set("這沒麼嗎哪啊吧呢")  # in Japanese character sets, but never in modern Japanese
# Mainland words with a different everyday word in Taiwan.
MAINLAND = re.compile("視頻|軟件|硬件|信息|短信|屏幕|網絡|默認|激活|打印|鼠標|服務器|加載|出租車|公交|早上好|立馬|"
                      "土豆|酸奶|充電寶|牛逼")
BRITISH = re.compile(r"\b(?:colours?|favourites?|honours?|neighbours?|humour|rumours?|grey|mum|mummy|centre|theatre|whilst|petrol|lorry|queue|realise[ds]?|apologise[ds]?|recognise[ds]?|travelling|cosy|pyjamas)\b",
                     re.IGNORECASE)


@dataclass(frozen=True)
class Check:
    kind: str  # a key of KINDS
    line: int | None  # None for the whole scene
    why: str
    ok: bool


def visible(response: dict) -> str:
    return THINK_BLOCK.sub("", (response.get("message") or {}).get("content") or "").strip()


def read_lines(content: str) -> dict[int, str]:
    """Translated lines by number. A line that wraps continues until the next blank line."""
    found: dict[int, str] = {}
    current = None
    for raw in content.splitlines():
        if match := LINE.match(raw):
            current = int(match[1])
            found.setdefault(current, match[2].strip())  # the first answer counts
        elif not raw.strip():
            current = None
        elif current is not None:
            found[current] = f"{found[current]} {raw.strip()}".strip()
    return found


def tidy(content: str, source: list[str]) -> bool:
    """Exactly one numbered line per input line, in order, without speaker names or anything else."""
    rows = [row.strip() for row in content.splitlines() if row.strip()]
    if len(rows) != len(source):
        return False
    for number, (row, original) in enumerate(zip(rows, source), 1):
        match = re.match(rf"\[{number}\]\s*(\S.*)", row)
        if not match or (SPEAKER.match(match[1]) and not SPEAKER.match(original)):
            return False
    return True


def unencodable(text: str, encoding: str) -> set[str]:
    found = set()
    for char in set(HAN.findall(text)):
        try:
            char.encode(encoding)
        except UnicodeEncodeError:
            found.add(char)
    return found


def script_problem(text: str, target: str) -> str | None:
    """Why the text is not written in the target language's script, or None."""
    if target == "en":
        wrong = {*HAN.findall(text), *KANA.findall(text), *FULLWIDTH_LATIN.findall(text)}
        return f"not English: {shown(wrong)}" if wrong else None
    if target == "zh":
        if kana := set(KANA.findall(text)):
            return f"kana left in: {shown(kana)}"
        text = text.replace("老么", "")  # the youngest child, right in Taiwan
        wrong = unencodable(text, "cp950") | (set(text) & SIMPLIFIED_IN_BIG5)
        if wrong:
            return f"not Traditional Chinese: {shown(wrong)}"
        return None if HAN.search(text) else "no Chinese"
    wrong = unencodable(text, "cp932") | (set(text) & CHINESE_ONLY)
    if wrong:
        return f"not Japanese: {shown(wrong)}"
    return None if KANA.search(text) else "no kana"


def shown(chars: set[str]) -> str:
    return "".join(sorted(chars)[:8])


def wording_problem(text: str, target: str) -> str | None:
    pattern = {"zh": MAINLAND, "en": BRITISH}.get(target)
    found = sorted({m[0] for m in pattern.finditer(text)}) if pattern else []
    if not found:
        return None
    return f"{'Mainland wording' if target == 'zh' else 'British spelling or wording'}: {', '.join(found)}"


def holds(check: dict, text: str) -> bool:
    text = text.replace("’", "'")
    if (must := check.get("must")) and not re.search(must, text, re.IGNORECASE):
        return False
    return not ((never := check.get("never")) and re.search(never, text, re.IGNORECASE))


def check_scene(expected: dict, content: str) -> list[Check]:
    """Every check of one translated scene. A missing line fails all of its own."""
    source, target = expected["lines"], expected["target"]
    lines = read_lines(content)
    text = "\n".join(lines.get(n, "") for n in range(1, len(source) + 1))
    checks = [Check("form", None, "one numbered line per input line and nothing else", tidy(content, source))]
    copied = [n for n, original in enumerate(source, 1) if lines.get(n) == original]
    script = f"line {copied[0]} left untranslated" if copied else script_problem(text, target)
    wording = wording_problem(text, target)
    checks.append(Check("locale", None, script or "written in the right script", script is None))
    if target != "ja":  # no list of Japanese wording to check
        checks.append(Check("locale", None, wording or "local spelling and words", wording is None))
    for number, original in enumerate(source, 1):
        line = lines.get(number, "")
        for term, translated in expected["terms"]:
            if term.lower() in original.lower():
                checks.append(Check("term", number, f"{term} = {translated}", translated.lower() in line.lower()))
        if tags := sorted(translate.TAG.findall(original)):
            checks.append(Check("form", number, f"keeps {' '.join(tags)}", sorted(translate.TAG.findall(line)) == tags))
        if limit := expected["limit"]:
            checks.append(Check("form", number, f"at most {limit} characters", 0 < len(line) <= limit))
    checks += [Check("meaning", c["line"], c["why"], bool(lines.get(c["line"])) and holds(c, lines[c["line"]]))
               for c in expected["checks"]]
    return checks


def grade(trial: dict, response: dict) -> str:
    """An outcome from grading.OUTCOMES. A scene passes only if every check does.

    Misformatted means that only its form is wrong: numbering, extra text, tags, or length.
    """
    if response.get("done_reason") == "length":
        return "truncated"
    content = visible(response)
    if not read_lines(content):
        return "malformed"
    failed = {c.kind for c in check_scene(translate.labels(trial), content) if not c.ok}
    return "passed" if not failed else "misformatted" if failed == {"form"} else "incorrect"


# --- facts for the report ------------------------------------------------------------------------

def scene_checks(trial: dict, record: dict | None) -> list[Check]:
    """The checks of a saved trial. A failed request fails them all."""
    content = visible(record["response"]) if record and "response" in record and "error" not in record else ""
    return check_scene(translate.labels(trial), content)


def direction(trial: dict) -> str:
    return f"{trial['expected']['source']}→{trial['expected']['target']}"


def translations(run) -> list[dict]:
    return [t for t in run.trials if t["kind"] == "translation"]


def rows(run, alias: str) -> list[dict]:
    """One row per direction, then one over all of them, with passed and planned checks of each kind."""
    results = [(direction(t), scene_checks(t, run.models[alias].records.get(t["id"]))) for t in translations(run)]
    if not results:
        return []
    names = [*dict.fromkeys(name for name, _ in results), ALL]
    found = []
    for name in names:
        scenes = [checks for where, checks in results if name in (where, ALL)]
        flat = [c for checks in scenes for c in checks]
        found.append({"run_id": run.run_id, "alias": alias, "direction": name, "scenes": len(scenes),
                      "clean_scenes": sum(all(c.ok for c in checks) for checks in scenes),
                      "passed": sum(c.ok for c in flat), "planned": len(flat),
                      "kinds": {kind: [sum(c.ok for c in flat if c.kind == kind), sum(c.kind == kind for c in flat)]
                                for kind in KINDS}})
    return found


def misses(run, alias: str) -> list[dict]:
    """Every failed check with the line it failed on."""
    found = []
    for trial in translations(run):
        record = run.models[alias].records.get(trial["id"])
        content = visible((record or {}).get("response") or {})
        lines = read_lines(content)
        for check in scene_checks(trial, record):
            if not check.ok:
                reply = lines.get(check.line, "") if check.line else ""
                found.append({"run_id": run.run_id, "alias": alias, "trial": trial["id"], **asdict(check), "reply": reply[:160]})
    return found


def latest(rows: list[dict], order: list[str]) -> list[dict]:
    """Each candidate's row per direction, from its latest run."""
    keep = {}
    for row in sorted(rows, key=lambda r: order.index(r["run_id"])):
        keep[row["alias"], row["direction"]] = row
    return list(keep.values())
