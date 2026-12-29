"""Rate translations without knowing which model wrote them.

  lab review RUN                    writes reviews/<run-id>.html (git-ignored), opened in a browser
  lab review RUN --ratings FILE     reads the ratings saved from that page into the model folder or
                                    role, as reviews/<run-id>.json, where lab report finds them

Every line of every version gets a score, and a scene's score is the average of its lines. The page
shows letters in an order that changes with every scene. It does not hold the model names; the order
is worked out again from the run and trial ids when the ratings come back.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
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


def page(run: runs.Run) -> str:
    trials = translation.translations(run)
    if not trials:
        raise ReviewError(f"{run.run_id} has no translated scenes")
    items = []
    for trial in trials:
        expected = trial["expected"]
        shown = {letter: reply(run.models[alias].records[trial["id"]]) for letter, alias in letters(run, trial).items()}
        items.append({
            "id": trial["id"], "title": f"{trial['case']} · {translation.direction(trial)}",
            "source": expected["source"], "target": expected["target"],
            "context": next(m["content"] for m in trial["payload"]["messages"] if m["role"] == "user").split("\n\nLines:")[0],
            "lines": expected["lines"],
            "versions": {letter: [lines.get(n, "") for n in range(1, len(expected["lines"]) + 1)] for letter, lines in shown.items()},
        })
    data = json.dumps({"run_id": run.run_id, "items": items}, ensure_ascii=False).replace("<", "\\u003c")
    return PAGE.replace("/*DATA*/", data)


def read_ratings(run: runs.Run, data: dict) -> dict[str, dict[str, list[int]]]:
    """Trial -> candidate -> score per line, from the letters of a saved ratings file.

    Only finished scenes, so that all candidates are compared on the same lines. A line that a
    candidate left out scores 1.
    """
    if not isinstance(data, dict) or data.get("run_id") != run.run_id:
        raise ReviewError(f"these ratings are not for {run.run_id}")
    trials = {t["id"]: t for t in translation.translations(run)}
    found = {}
    for trial_id, scores in data.get("ratings", {}).items():
        if trial_id not in trials:
            raise ReviewError(f"unknown trial {trial_id!r} in the ratings")
        trial = trials[trial_id]
        names, count = letters(run, trial), len(trial["expected"]["lines"])
        for letter, by_line in scores.items():
            if type(by_line) is int:
                raise ReviewError("these ratings score whole scenes; write the page again and score each line")
            if (letter not in names or not isinstance(by_line, list) or len(by_line) != count
                    or any(s is not None and (type(s) is not int or s not in SCORES) for s in by_line)):
                raise ReviewError(f"{trial_id}: bad rating {letter}={by_line!r}")
        filled = {}
        for letter, alias in names.items():
            lines = reply(run.models[alias].records[trial_id])
            filled[alias] = [score if lines.get(n) else min(SCORES) for n, score in enumerate(scores.get(letter, [None] * count), 1)]
        if all(None not in by_line for by_line in filled.values()):
            found[trial_id] = filled
    if not found:
        raise ReviewError("the file holds no finished scene: score every line of every version in at least one")
    return found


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
    trials = {t["id"]: t for t in translation.translations(run)}
    saved = json.loads(path.read_text(encoding="utf-8"))["ratings"]
    ratings = {t: {alias: mean(lines) for alias, lines in s.items()} for t, s in saved.items() if t in trials and len(s) > 1}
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
                      "by_direction": {d: round(mean(s), 2) for d, s in by_direction.items()}})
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
  fieldset label { border: 1px solid var(--line); border-radius: 6px; padding: 0 .55rem; cursor: pointer; font-weight: normal; }
  fieldset label:has(:checked) { background: var(--accent); color: #fff; }
  td:focus-within { outline: 3px solid var(--accent); outline-offset: -3px; }
  fieldset input { position: absolute; opacity: 0; width: 0; }
</style>
<header>
  <h1 id="title"></h1>
  <span id="progress"></span>
  <select id="jump" aria-label="Scene"></select>
  <button id="back">Previous</button>
  <button id="next">Next</button>
  <button id="save">Save ratings</button>
</header>
<main>
  <p>Score every line as a reader: 1 unusable, 2 poor, 3 usable after editing, 4 good, 5 publishable as it is.
     Press 1 to 5 to score the outlined line and move on. Identical translations of a line share their score.
     A scene scores the average of its lines, and counts once all of them are scored.
     The letters mean a different model in every scene. Scores are kept in this browser until you save them.</p>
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
const open = item => cells(item).filter(([v, i]) => !scoreOf(item, v, i));
const done = item => open(item).length === 0;
const inputs = (v, i) => document.getElementsByName(`${v}-${i}`);

function progress() {
  const item = data.items[at], all = cells(item).length;
  byId("progress").textContent =
    `${all - open(item).length}/${all} lines here · ${data.items.filter(done).length}/${data.items.length} scenes`;
  data.items.forEach((item, i) => { byId("jump").options[i].textContent = (done(item) ? "✓ " : "") + item.title; });
}
function rate(item, version, i, score) {
  for (const v of Object.keys(item.versions)) {
    if (item.versions[v][i] !== item.versions[version][i]) continue;
    ((ratings[item.id] ||= {})[v] ||= item.lines.map(() => null))[i] = score;
    inputs(v, i)[score - 1].checked = true;
  }
  try { localStorage.setItem(key, JSON.stringify(ratings)); } catch { /* as above */ }
  progress();
}
function focusOpen(item, after = -1) {
  const all = cells(item), isOpen = ([v, i]) => !scoreOf(item, v, i);
  const next = all.slice(after + 1).find(isOpen) || all.find(isOpen);
  if (!next) return byId(at < data.items.length - 1 ? "next" : "save").focus();
  const input = inputs(...next)[0];
  input.focus({ preventScroll: true });
  if (after >= 0) input.closest("td").scrollIntoView({ block: "nearest", inline: "nearest" });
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
  item.lines.forEach((line, i) => {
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
      for (let score = 1; score <= 5; score++) {
        const label = add(group, "label"), input = add(label, "input");
        input.type = "radio";
        input.name = `${v}-${i}`;
        input.checked = scoreOf(item, v, i) === score;
        input.onchange = () => rate(item, v, i, score);
        label.append(String(score));
      }
    }
  });
  progress();
  scrollTo(0, 0);
  focusOpen(item);
}
data.items.forEach(() => add(byId("jump"), "option"));
byId("scene").onkeydown = event => {
  if (!/^[1-5]$/.test(event.key) || event.ctrlKey || event.altKey || event.metaKey || event.target.type !== "radio") return;
  event.preventDefault();
  const item = data.items[at], [v, i] = event.target.name.split("-");
  rate(item, v, Number(i), Number(event.key));
  focusOpen(item, cells(item).findIndex(([w, j]) => w === v && j === Number(i)));
};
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
show(data.items.findIndex(item => !done(item)));
</script>
</html>
"""
