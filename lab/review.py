"""Rate translations without knowing which model wrote them.

  lab review RUN                    writes reviews/<run-id>.html (git-ignored), opened in a browser
  lab review RUN --ratings FILE     reads the ratings saved from that page into the model folder or
                                    role, as reviews/<run-id>.json, where lab report finds them

  lab review RUN --judge MODEL      lets a language model score the run first, through omp (see judge.py)

Every line of every version gets a score. Your score counts where you gave one, otherwise the mean
of the judges. A scene's score is the average of its lines. The page shows letters in an order that
changes with every scene. It does not hold the model names; the order is worked out again from the
run and trial ids when the ratings come back.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from statistics import mean
import string

from . import publish, runs, translation
from .cases import translate
from .paths import MODELS, ROOT, RUNS

PAGES = ROOT / "reviews"
SCORES = range(1, 6)


class ReviewError(ValueError):
    pass


def find(run_id: str) -> runs.Run:
    """A raw run on this machine, or else its published archive."""
    if (RUNS / run_id / "run.json").is_file():
        return runs.read_directory(RUNS / run_id)
    for folder in (MODELS, MODELS.parent / "roles"):
        for path in folder.glob(f"*/runs/{run_id}.tar.gz"):
            if path.read_bytes().startswith(publish.LFS_POINTER.encode()):
                raise ReviewError(f"{path.relative_to(ROOT)} is not downloaded; run git lfs pull")
            return runs.read_archive(path)
    raise ReviewError(f"no run {run_id!r} in runs/ or in a runs/ folder of a model or role")


def letters(run: runs.Run, trial: dict) -> dict[str, str]:
    """Letter -> candidate, shuffled per scene. Only candidates with a readable translation take part."""
    aliases = sorted(a for a, m in run.models.items() if reply(m.records.get(trial["id"])))
    random.Random(f"{run.run_id}/{trial['id']}").shuffle(aliases)
    return dict(zip(string.ascii_uppercase, aliases))


def reply(record: dict | None) -> dict[int, str]:
    if not record or "error" in record or "response" not in record:
        return {}
    return translation.read_lines(translation.visible(record["response"]))


def items(run: runs.Run, stored: dict | None = None) -> list[dict]:
    """The scenes as the page and the judges get them, with the judges' scores if there are any."""
    trials = translation.translations(run)
    if not trials:
        raise ReviewError(f"{run.run_id} has no translated scenes")
    judges = (stored or {}).get("judges", {})
    found = []
    for trial in trials:
        expected, names = trial["expected"], letters(run, trial)
        records = {letter: run.models[alias].records[trial["id"]] for letter, alias in names.items()}
        shown = {letter: reply(record) for letter, record in records.items()}
        failed = {letter: [c for c in translation.scene_checks(trial, record) if c.line and not c.ok] for letter, record in records.items()}
        before, _, script = next(m["content"] for m in trial["payload"]["messages"] if m["role"] == "user").partition("\n\nLines:")
        found.append({
            "id": trial["id"], "title": f"{trial['case']} · {translation.direction(trial)}",
            "source": expected["source"], "target": expected["target"], "context": before,
            "lines": expected["lines"], "script": [re.sub(r"^\[\d+\]\s*", "", row) for row in script.strip().splitlines()],
            "versions": {letter: [lines.get(n, "") for n in range(1, len(expected["lines"]) + 1)] for letter, lines in shown.items()},
            "judges": {name: {letter: judge["scores"][trial["id"]][alias] for letter, alias in names.items()}
                       for name, judge in judges.items() if trial["id"] in judge["scores"]},
            "notes": {name: {letter: notes[alias] for letter, alias in names.items() if alias in notes}
                      for name, judge in judges.items() if (notes := judge["notes"].get(trial["id"]))},
            "failed": {letter: {str(n): [c.why for c in checks if c.line == n] for n in {c.line for c in checks}}
                       for letter, checks in failed.items() if checks},
        })
    return found


def page(run: runs.Run, stored: dict | None = None) -> str:
    data = json.dumps({"run_id": run.run_id, "items": items(run, stored)}, ensure_ascii=False).replace("<", "\\u003c")
    return PAGE.replace("/*DATA*/", data)


def read_ratings(run: runs.Run, data: dict) -> dict[str, dict[str, list[int | None]]]:
    """Trial -> candidate -> score per line, from the letters of a saved ratings file. None is a line without a score."""
    if not isinstance(data, dict) or data.get("run_id") != run.run_id:
        raise ReviewError(f"these ratings are not for {run.run_id}")
    trials = {t["id"]: t for t in translation.translations(run)}
    found = {}
    for trial_id, scores in data.get("ratings", {}).items():
        if trial_id not in trials:
            raise ReviewError(f"unknown trial {trial_id!r} in the ratings")
        names, count = letters(run, trials[trial_id]), len(trials[trial_id]["expected"]["lines"])
        for letter, by_line in scores.items():
            if type(by_line) is int:
                raise ReviewError("these ratings score whole scenes; write the page again and score each line")
            if (letter not in names or not isinstance(by_line, list) or len(by_line) != count
                    or any(s is not None and (type(s) is not int or s not in SCORES) for s in by_line)):
                raise ReviewError(f"{trial_id}: bad rating {letter}={by_line!r}")
        given = {names[letter]: by_line for letter, by_line in sorted(scores.items()) if any(by_line)}
        if given:
            found[trial_id] = given
    if not found:
        raise ReviewError("the file holds no ratings")
    return found


def read_judge(run: runs.Run, data: dict) -> dict:
    """What a judge gave: a ratings file that may also hold notes, by trial, letter, and line."""
    trials = {t["id"]: t for t in translation.translations(run)}
    notes = {t: {letters(run, trials[t])[letter]: lines for letter, lines in by_letter.items()} for t, by_letter in data.get("notes", {}).items()}
    scores = read_ratings(run, data)
    for trial_id, trial in trials.items():
        if set(scores.get(trial_id, {})) != set(letters(run, trial).values()):
            raise ReviewError(f"the judge did not score all of {trial_id}")
    return {"scores": scores, "notes": notes}


def combine(run: runs.Run, stored: dict) -> dict[str, dict[str, list[float]]]:
    """Trial -> candidate -> score per line: yours, or else the mean of the judges.

    Only scenes where every line of every version has a score, so that all candidates are compared
    on the same lines. A line that a candidate left out scores 1.
    """
    judges = [judge["scores"] for judge in stored.get("judges", {}).values()]
    found = {}
    for trial in translation.translations(run):
        def score(alias: str, index: int) -> float | None:
            def given(by_trial: dict) -> int | None:
                by_line = by_trial.get(trial["id"], {}).get(alias)
                return by_line[index] if by_line else None
            if not reply(run.models[alias].records[trial["id"]]).get(index + 1):
                return min(SCORES)
            if mine := given(stored["ratings"]):
                return mine
            theirs = [s for by_trial in judges if (s := given(by_trial))]
            return mean(theirs) if theirs else None

        scene = {alias: [score(alias, i) for i in range(len(trial["expected"]["lines"]))] for alias in letters(run, trial).values()}
        if scene and all(None not in by_line for by_line in scene.values()):
            found[trial["id"]] = scene
    return found


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"ratings": {}, "judges": {}}


def home(run: runs.Run) -> Path:
    folder = publish.home(run.family)
    if folder is None:
        raise ReviewError(f"run {run.run_id} belongs to unknown family or role {run.family!r}")
    return folder / "reviews" / f"{run.run_id}.json"


# --- facts for the report ------------------------------------------------------------------------

def rows(folder: Path, run: runs.Run) -> list[dict]:
    """Each candidate's scores in one run, where a scene scores the mean of its lines. Scenes with
    a single version are left out: nothing to compare."""
    path = folder / "reviews" / f"{run.run_id}.json"
    if not path.is_file():
        return []
    stored = load(path)
    trials = {t["id"]: t for t in translation.translations(run)}
    ratings = {t: {alias: mean(lines) for alias, lines in s.items()} for t, s in combine(run, stored).items() if len(s) > 1}
    found = []
    for alias in run.models:
        scores = {t: s[alias] for t, s in ratings.items() if alias in s}
        if not scores:
            continue
        by_direction: dict[str, list[float]] = {}
        for trial_id, score in scores.items():
            by_direction.setdefault(translation.direction(trials[trial_id]), []).append(score)
        found.append({"run_id": run.run_id, "alias": alias, "rated": len(scores), "mean": round(mean(scores.values()), 2),
                      "top": sum(score == max(ratings[t].values()) for t, score in scores.items()),
                      "by_direction": {d: round(mean(s), 2) for d, s in by_direction.items()},
                      "by_hand": sum(s is not None for t in scores for s in stored["ratings"].get(t, {}).get(alias, [])),
                      "lines": sum(len(trials[t]["expected"]["lines"]) for t in scores),
                      "judges": {name: round(mean(mean(judge["scores"][t][alias]) for t in scores), 2)
                                 for name, judge in stored["judges"].items()}})
    return found


def latest(rows: list[dict], order: list[str]) -> list[dict]:
    """The latest reviewed run only: scores from different sittings are not comparable."""
    last = max((order.index(r["run_id"]) for r in rows), default=None)
    return [r for r in rows if order.index(r["run_id"]) == last]


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind translation review</title>
<style>
  :root { color-scheme: light dark; --line: #8885; --soft: #8882; --accent: #2b6cb0; }
  body { font: 16px/1.6 system-ui, "Noto Sans TC", "Noto Sans JP", sans-serif; margin: 0; }
  header { position: sticky; top: 0; background: Canvas; border-bottom: 1px solid var(--line); padding: .6rem 1rem;
           display: flex; gap: .6rem; align-items: center; flex-wrap: wrap; z-index: 1; }
  main { padding: 1rem; }
  h1 { font-size: 1.1rem; margin: 0; flex: 1; }
  button, select { font: inherit; padding: .25rem .7rem; }
  pre { white-space: pre-wrap; font: inherit; background: var(--soft); padding: .6rem .8rem; border-radius: 6px; max-width: 60rem; }
  .scroll { overflow-x: auto; }
  table { border-collapse: collapse; min-width: 100%; }
  th, td { border: 1px solid var(--line); padding: .45rem .6rem; vertical-align: top; text-align: left; min-width: 13rem; }
  th:first-child, td:first-child { min-width: 1.5rem; text-align: right; opacity: .6; }
  td:nth-child(2) { background: var(--soft); }
  td { scroll-margin: 6rem 1rem 1rem; }
  .missing { color: #c53030; }
  fieldset { border: 0; margin: .4rem 0 0; padding: 0; display: flex; gap: .3rem; }
  fieldset span { opacity: .6; min-width: 1rem; }
  fieldset label.judged { background: #f6c453; color: #222; }
  .said, .rule { font-size: .8rem; line-height: 1.4; margin-top: .3rem; }
  .said { opacity: .75; }
  .rule { color: #c53030; }
  .split .said b { background: #f6c453; color: #222; border-radius: 4px; padding: 0 .3rem; }
  .clear:not(:focus-within, :hover) { opacity: .45; }
  fieldset label:has(:checked) { background: var(--accent); color: #fff; }
  .key { border-radius: 4px; padding: 0 .4rem; }
  fieldset label { border: 1px solid var(--line); border-radius: 6px; padding: 0 .55rem; cursor: pointer; font-weight: normal; }
  td:focus-within { outline: 3px solid var(--accent); outline-offset: -3px; }
  fieldset input { position: absolute; opacity: 0; width: 0; }
</style>
<header>
  <h1 id="title"></h1>
  <span id="progress"></span>
  <select id="jump" aria-label="Scene"></select>
  <button id="check">Next to check (N)</button>
  <button id="back">Previous</button>
  <button id="next">Next</button>
  <button id="save">Save ratings</button>
</header>
<main>
  <p>Score every line as a reader: 1 unusable, 2 poor, 3 usable after editing, 4 good, 5 publishable as it is.
     Press 1 to 5 to score the outlined line and move on, the arrow keys to move without scoring, and Backspace to take
     your score back. Identical translations of a line share their score.
     A scene scores the average of its lines, and counts once all of them are scored.
     The letters mean a different model in every scene. Scores are kept in this browser until you save them.</p>
  <p id="legend"><span class="key" style="background: var(--accent); color: #fff">Yours</span> counts instead of the
     <span class="key" style="background: #f6c453; color: #222">judges' mean</span>, so score only the lines where you disagree.
     Faded lines were scored 1 or 2 by every judge. <b>To check</b> means that the judges are 2 or more points apart.</p>
  <pre id="context"></pre>
  <div class="scroll"><table id="scene"></table></div>
</main>
<script type="application/json" id="data">/*DATA*/</script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);
const byId = id => document.getElementById(id);
const key = "lab-review-lines-" + data.run_id;
const LANG = { zh: "zh-Hant-TW", ja: "ja", en: "en-US" };
let ratings = {}, at = 0;
try { ratings = JSON.parse(localStorage.getItem(key)) || {}; } catch { /* storage is off: scores last until the page closes */ }

function add(parent, tag, text, lang) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (lang) node.lang = lang;
  parent.append(node);
  return node;
}
const scoreOf = (item, v, i) => ((ratings[item.id] || {})[v] || [])[i];
// Lines to score, in reading order: every version of line 1, then of line 2.
const cells = item => item.lines.flatMap((_, i) => Object.keys(item.versions).filter(v => item.versions[v][i]).map(v => [v, i]));
const judged = (item, v, i) => Object.entries(item.judges).map(([name, scores]) => [name, scores[v][i]]).filter(([, s]) => s);
const values = (item, v, i) => judged(item, v, i).map(([, s]) => s);
const split = (item, v, i) => { const s = values(item, v, i); return s.length > 1 && Math.max(...s) - Math.min(...s) >= 2; };
const clearlyBad = (item, v, i) => { const s = values(item, v, i); return s.length > 0 && Math.max(...s) <= 2; };
const mine = item => cells(item).filter(([v, i]) => scoreOf(item, v, i));
const toCheck = item => cells(item).filter(([v, i]) => !scoreOf(item, v, i) && split(item, v, i));
const done = item => cells(item).every(([v, i]) => scoreOf(item, v, i) || judged(item, v, i).length);
const hasJudges = data.items.some(item => Object.keys(item.judges).length);
const inputs = (v, i) => document.getElementsByName(`${v}-${i}`);

function progress() {
  const item = data.items[at];
  byId("progress").textContent = `${mine(item).length}/${cells(item).length} scored by you here · `
    + (hasJudges ? `${toCheck(item).length} to check` : `${data.items.filter(done).length}/${data.items.length} scenes`);
  byId("check").disabled = !toCheck(item).length;
  data.items.forEach((item, i) => { byId("jump").options[i].textContent = hasJudges
    ? `${item.title} (${toCheck(item).length} to check)` : (done(item) ? "✓ " : "") + item.title; });
}
function rate(item, version, i, score) {
  for (const v of Object.keys(item.versions)) {
    if (item.versions[v][i] !== item.versions[version][i]) continue;
    ((ratings[item.id] ||= {})[v] ||= item.lines.map(() => null))[i] = score;
    for (const input of inputs(v, i)) input.checked = Number(input.value) === score;
  }
  try { localStorage.setItem(key, JSON.stringify(ratings)); } catch { /* as above */ }
  progress();
}
function focusCell([v, i], scroll = true) {
  const group = [...inputs(v, i)], input = group.find(one => one.checked) || group[0];
  input.focus({ preventScroll: true });
  if (scroll) input.closest("td").scrollIntoView({ block: "nearest", inline: "nearest" });
}
function focusOpen(item, after = -1) {
  const all = cells(item), isOpen = ([v, i]) => !scoreOf(item, v, i);
  const next = all.slice(after + 1).find(isOpen) || (hasJudges ? undefined : all.find(isOpen));
  if (next) focusCell(next, after >= 0);
  else byId(at < data.items.length - 1 ? "next" : "save").focus();
}
function focusCheck() {
  const item = data.items[at], all = cells(item), list = toCheck(item), here = document.activeElement.closest("td");
  const place = ([v, i]) => all.findIndex(([w, j]) => w === v && j === i);
  const now = here ? all.findIndex(([v, i]) => inputs(v, i)[0].closest("td") === here) : -1;
  if (list.length) focusCell(list.find(cell => place(cell) > now) || list[0]);
}
function show(index) {
  at = Math.max(0, Math.min(data.items.length - 1, index));
  const item = data.items[at], versions = Object.keys(item.versions), table = byId("scene");
  byId("title").textContent = item.title;
  byId("context").textContent = item.context;
  byId("jump").selectedIndex = at;
  byId("back").disabled = at === 0;
  byId("next").disabled = at === data.items.length - 1;
  table.replaceChildren();
  const head = add(add(table, "thead"), "tr");
  add(head, "th", "#");
  add(head, "th", "Source");
  for (const v of versions) add(head, "th", v);
  const body = add(table, "tbody");
  item.script.forEach((line, i) => {
    const row = add(body, "tr");
    add(row, "td", i + 1);
    add(row, "td", line, LANG[item.source]);
    for (const v of versions) {
      const text = item.versions[v][i], cell = add(row, "td");
      add(cell, "div", text || "(missing, scores 1)", LANG[item.target]).className = text ? "" : "missing";
      if (!text) continue;
      const group = add(cell, "fieldset");
      group.setAttribute("aria-label", `Score for line ${i + 1}, version ${v}`);
      add(group, "span", v);
      const said = judged(item, v, i), suggested = Math.round(said.reduce((sum, [, s]) => sum + s, 0) / said.length);
      cell.classList.toggle("split", split(item, v, i));
      cell.classList.toggle("clear", clearlyBad(item, v, i));
      for (let score = 1; score <= 5; score++) {
        const label = add(group, "label"), input = add(label, "input");
        input.type = "radio";
        input.name = `${v}-${i}`;
        input.checked = scoreOf(item, v, i) === score;
        input.value = score;
        input.onclick = () => rate(item, v, i, scoreOf(item, v, i) === score ? null : score);
        if (suggested === score) label.className = "judged";
        label.append(String(score));
      }
      if (said.length) {
        const line = add(cell, "div");
        line.className = "said";
        add(line, "b", said.map(([name, s]) => `${name} ${s}`).join(" · "));
        for (const [name] of said) {
          const note = ((item.notes[name] || {})[v] || {})[i + 1];
          if (note) add(line, "div", `${name}: ${note}`);
        }
      }
      for (const why of (item.failed[v] || {})[i + 1] || []) add(cell, "div", `Failed rule: ${why}`).className = "rule";
    }
  });
  progress();
  scrollTo(0, 0);
  focusOpen(item);
}
data.items.forEach(() => add(byId("jump"), "option"));
byId("scene").onkeydown = event => {
  if (event.ctrlKey || event.altKey || event.metaKey || event.target.type !== "radio") return;
  const item = data.items[at], all = cells(item), v = event.target.name.split("-")[0], i = Number(event.target.name.split("-")[1]);
  const here = all.findIndex(([w, j]) => w === v && j === i);
  const moves = {
    ArrowLeft: () => all[here - 1], ArrowRight: () => all[here + 1],
    ArrowUp: () => all.findLast(([w, j]) => w === v && j < i), ArrowDown: () => all.find(([w, j]) => w === v && j > i),
  };
  if (/^[1-5]$/.test(event.key)) {
    rate(item, v, i, Number(event.key));
    focusOpen(item, here);
  } else if (event.key === "Backspace" || event.key === "Delete") rate(item, v, i, null);
  else if (event.key in moves) { const cell = moves[event.key](); if (cell) focusCell(cell); }
  else return;
  event.preventDefault();
};
document.onkeydown = event => {
  if (event.key.toLowerCase() === "n" && !event.ctrlKey && !event.altKey && !event.metaKey && event.target.tagName !== "SELECT") focusCheck();
};
byId("check").onclick = focusCheck;
byId("legend").hidden = !hasJudges;
byId("check").hidden = !hasJudges;
byId("jump").onchange = event => show(event.target.selectedIndex);
byId("back").onclick = () => show(at - 1);
byId("next").onclick = () => show(at + 1);
byId("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify({ run_id: data.run_id, ratings }, null, 2)], { type: "application/json" }));
  link.download = `ratings-${data.run_id}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
show(data.items.findIndex(item => hasJudges ? toCheck(item).length : !done(item)));
</script>
</html>
"""
