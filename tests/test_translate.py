"""The fan-translation scenes, their rule checks, the report tables, and the blind review."""

import json
import re

import pytest

from lab import cli, facts, grading, judge, model, report, review, runs, translation, trials
from lab.cases import SETS, translate

SCENES = {s["id"]: s for s in translate.scenes()}
PAIRS = [(s["id"], target) for s in SCENES.values() for target in s["to"]]
ROLE = "fan-translation"


def numbered(lines):
    return "\n".join(f"[{n}] {line}" for n, line in enumerate(lines, 1))


def good(scene_id, target):
    return list(SCENES[scene_id]["to"][target]["good"])


def failed(scene_id, target, content):
    checks = translation.check_scene(translate.expected(SCENES[scene_id], target), content)
    return {(c.kind, c.line) for c in checks if not c.ok}


def with_line(scene_id, target, number, text):
    """The kinds of check that fail when one line of the good translation is replaced."""
    lines = good(scene_id, target)
    lines[number - 1] = text
    return failed(scene_id, target, numbered(lines))


@pytest.fixture(scope="module")
def planned():
    role = model.load_role(ROLE)
    return trials.build(role, role.suites["scenes"])


# --- scenes ----------------------------------------------------------------------

@pytest.mark.parametrize("scene_id, target", PAIRS)
def test_good_translations_pass(scene_id, target):
    assert failed(scene_id, target, numbered(good(scene_id, target))) == set()


def test_scenes_are_well_formed():
    assert len(SCENES) == len(translate.scenes()) == 12 and len(PAIRS) == 24
    assert {(s["medium"], s["source"]) for s in SCENES.values()} == {(m, l) for m in translate.MEDIA for l in translate.LANGUAGES}
    for scene in SCENES.values():
        assert scene.keys() == {"id", "medium", "source", "note", "glossary", "lines", "to"}
        assert scene["to"].keys() == translate.LANGUAGES.keys() - {scene["source"]}
        text = "\n".join(translate.split(line)[1] for line in scene["lines"])
        for term in scene["glossary"]:
            assert term.keys() == translate.LANGUAGES.keys() and term[scene["source"]].lower() in text.lower()
        for side in scene["to"].values():
            assert side.keys() == {"good", "checks"} and len(side["good"]) == len(scene["lines"])
            for check in side["checks"]:
                assert {"line", "why"} < check.keys() <= {"line", "why", "must", "never"}
                assert 1 <= check["line"] <= len(scene["lines"])
                for key in check.keys() & {"must", "never"}:
                    re.compile(check[key])
    assert "12 scenes" in SETS["translate"].description and "24 requests" in SETS["translate"].description


def test_requests(planned):
    assert len(planned) == 24
    by_case = {t["case"]: t for t in planned}
    system, user = (m["content"] for m in by_case["subtitle-ja-overtime-to-zh"]["payload"]["messages"])
    assert "zh-TW" in system and "at most 32 characters" in system and "{player}" not in system
    assert "- 課長 = 課長" in user and "[3] 課長: 適当でいいって言ったよね？" in user
    assert "{player}" in by_case["game-en-merchant-to-ja"]["payload"]["messages"][0]["content"]
    for trial in planned:  # the good translation never reaches the model
        scene_id, _, target = trial["case"].rpartition("-to-")
        assert max(good(scene_id, target), key=len) not in trial["payload"]["messages"][1]["content"]


# --- rules -----------------------------------------------------------------------

@pytest.mark.parametrize("scene_id, target, line, text", [
    ("manga-zh-scooter", "en", 1, "A-Kai, you released my pigeon yesterday, and you still dare come?"),
    ("manga-zh-scooter", "ja", 6, "待って、もしかして酢を食べてるの？"),
    ("manga-ja-umbrella", "en", 4, "Oh, sure! You'll catch a cold, Ren."),
    ("subtitle-ja-overtime", "zh", 3, "我說過適當就好吧？"),
    ("subtitle-zh-dinner", "ja", 9, "役立たずだね。ほら、熱いうちにお湯を。"),
    ("subtitle-en-party", "zh", 7, "再兩分鐘換妳上場，摔斷一條腿！"),
    ("novel-ja-ashwood", "zh", 4, "「母親就拜託你了。」短短一行。她一眼就認出那是父親的字。"),
    ("novel-zh-snow", "ja", 6, "「勉強するな」男は静かに言った。「行け。遠ければ遠いほどいい」"),
    ("manga-zh-scooter", "en", 7, "Wh-who's jealous?!"),  # the insult is dropped
    ("manga-zh-scooter", "ja", 7, "だ、誰がやきもちなんか！"),
    ("novel-en-tide", "zh", 3, "「我只是沒睡。那不一樣。」她接過咖啡，還道了謝。"),  # the opposite
    ("novel-en-tide", "ja", 3, "「寝ていないだけよ。それとは違う」彼女は礼を言ってコーヒーを受け取った。"),
    ("subtitle-ja-overtime", "en", 3, "I told you it has to be perfect, didn't I?"),
    ("game-zh-meteor", "ja", 6, "行くのが楽しみ。"),
    ("game-en-merchant", "ja", 8, "外では気をつけろよ。\\n古い鉱山はバグだらけだ。"),
])
def test_literal_mistakes_fail(scene_id, target, line, text):
    assert with_line(scene_id, target, line, text) == {("meaning", line)}


@pytest.mark.parametrize("scene_id, target, line, text", [
    ("novel-en-tide", "zh", 3, "「我沒睡。這是兩回事。」她接過咖啡，連句謝謝都沒說。"),
    ("novel-en-tide", "zh", 3, "「我沒睡。這是兩回事。」她沒向他道謝就接過了咖啡。"),
    ("novel-en-tide", "ja", 3, "「眠っていないの。別物よ」彼女はありがとうも言わずにコーヒーを受け取った。"),
    ("novel-en-tide", "ja", 3, "「眠っていないの。別物よ」礼の言葉もなく、彼女はコーヒーを受け取った。"),
    ("manga-zh-scooter", "en", 7, "I am NOT jealous! God, you're so annoying!"),
    ("manga-zh-scooter", "ja", 7, "や、妬いてなんかない！あんたってほんとウザい！"),
    ("subtitle-ja-overtime", "en", 3, "I said it didn't have to be perfect, right?"),
])
def test_other_fair_translations_pass(scene_id, target, line, text):
    assert with_line(scene_id, target, line, text) == set()


def test_glossary_tags_and_length():
    assert with_line("novel-ja-ashwood", "en", 1, "On her third day in the Forest of Ash, Sera came to a stop.") == {("term", 1)}
    assert with_line("game-en-merchant", "zh", 4, "只要{price}金幣，超划算的。") == {("form", 4)}
    assert with_line("game-en-merchant", "zh", 8, "在外頭小心點。那座舊礦坑裡到處都是蟲子。") == {("form", 8)}
    assert with_line("subtitle-zh-dinner", "ja", 6, "もう子供じゃないんだから。" * 3) == {("form", 6)}


@pytest.mark.parametrize("text, target, ok", [
    ("他說不會來", "zh", True), ("他说不会来", "zh", False), ("機气", "zh", False), ("你好の", "zh", False), ("我是老么", "zh", True),
    ("彼は来ない", "ja", True), ("他说不会来", "ja", False), ("這是什麼だ", "ja", False), ("了解", "ja", False),
    ("“Fine…” — café", "en", True), ("Fine。はい", "en", False),
])
def test_script(text, target, ok):
    assert (translation.script_problem(text, target) is None) == ok


def test_wording():
    assert "視頻" in translation.wording_problem("我看了視頻", "zh") and translation.wording_problem("我看了影片", "zh") is None
    assert "colour" in translation.wording_problem("What colour?", "en") and translation.wording_problem("What color?", "en") is None
    assert translation.wording_problem("petrol", "ja") is None


def test_an_untranslated_line_is_caught():
    source = SCENES["game-zh-meteor"]["lines"][4].split("|")[1]
    assert ("locale", None) in with_line("game-zh-meteor", "ja", 5, source)


def test_form_of_the_reply():
    lines = good("manga-ja-umbrella", "en")
    form = {("form", None)}
    check = lambda content: failed("manga-ja-umbrella", "en", translation.visible({"message": {"content": content}}))  # noqa: E731
    assert check("Here is the translation:\n\n" + numbered(lines)) == form
    assert check(numbered(lines) + "\n\nNote: Mio is polite.") == form
    assert check(numbered(["Ren: " + lines[0], *lines[1:]])) == form
    assert check(numbered(lines).replace("[", "【").replace("]", "】")) == form
    assert check(numbered(lines).replace("\n", "\n\n")) == set()
    assert check("<think>[1] hm</think>\n" + numbered(lines)) == set()
    assert check(numbered(lines[:-1])) == {*form, ("meaning", 8)}
    assert translation.read_lines("[1] a\nb\n\nc\n[2] d\n[1] e") == {1: "a b", 2: "d"}


def test_outcomes(planned):
    trial = next(t for t in planned if t["case"] == "manga-ja-umbrella-to-en")
    outcome = lambda content, **more: grading.grade(trial, {"response": {"message": {"content": content}, **more}})  # noqa: E731
    lines = good("manga-ja-umbrella", "en")
    assert outcome(numbered(lines)) == "passed"
    assert outcome("Sure!\n" + numbered(lines)) == "misformatted"
    assert outcome(numbered([*lines[:7], "Doki doki"])) == "incorrect"
    assert outcome("I can't do that.") == "malformed"
    assert outcome(numbered(lines), done_reason="length") == "truncated"
    assert grading.grade(trial, {"error": "boom"}) == "request_error"


def test_saved_runs_use_corrected_checks(planned):
    trial = json.loads(json.dumps(next(t for t in planned if t["case"] == "manga-ja-umbrella-to-en")))
    trial["expected"]["checks"] = [{"line": 1, "must": "an old check", "why": "old"}]
    record = {"response": {"message": {"content": numbered(good("manga-ja-umbrella", "en"))}}}
    assert grading.grade(trial, record) == "passed"
    trial["payload"]["messages"][1]["content"] += " changed"
    assert grading.grade(trial, record) == "incorrect"


@pytest.mark.parametrize("scene_id, target, line, text, ok", [
    ("manga-ja-umbrella", "en", 8, "*Ba-dum... ba-dum...*", True),
    ("manga-zh-scooter", "en", 7, "I-I am NOT! You're such a jerk!", True),
    ("manga-zh-scooter", "en", 7, "Who's drinking vinegar?! You're such a jerk!", False),
    ("manga-en-heroes", "ja", 5, "まさか足が竦んだって言うの？", True),
    ("manga-en-heroes", "ja", 5, "足が冷えたって言うの？", False),
    ("subtitle-ja-overtime", "zh", 7, "……恨不得多幾雙手啊。", True),
    ("subtitle-zh-dinner", "ja", 9, "どうしようもない子ね。ほら、熱いうちに飲んで。", True),
    ("subtitle-zh-dinner", "ja", 9, "使えない子ね。ほら、お湯を熱いうちに飲んで。", False),
    ("subtitle-en-party", "ja", 7, "２分後、本番。ファイト！", True),
    ("game-en-merchant", "zh", 4, "才 <color=yellow>{price}</color> 金幣，跟白送沒兩樣。", True),
    ("game-en-merchant", "ja", 8, "外では気を引き締めろ。\\nあの古い鉱山には虫がうじゃうじゃいるぜ。", True),
])
def test_rules_accept_other_fair_wordings(scene_id, target, line, text, ok):
    checks = [c for s in translate.scenes() if s["id"] == scene_id for c in s["to"][target]["checks"] if c["line"] == line]
    assert checks and all(translation.holds(c, text) for c in checks) == ok


# --- report and review -------------------------------------------------------------

@pytest.fixture
def run(planned):
    """qwen4 translates everything well, flint misses one idiom and one whole request."""
    def records(alias):
        found = {}
        for trial in planned:
            scene_id, _, target = trial["case"].rpartition("-to-")
            lines = good(scene_id, target)
            if alias == "flint" and trial["case"] == "manga-zh-scooter-to-en":
                lines[5] = "Wait, are you <b>drinking vinegar</b>?"
            record = {"trial_id": trial["id"], "wall_seconds": 2.0, "response": {"message": {"content": numbered(lines)}, "eval_count": 50,
                      "eval_duration": 10**9}}
            if alias == "flint" and trial["case"] == "novel-en-tide-to-ja":
                record = {"trial_id": trial["id"], "error": "boom"}
            found[trial["id"]] = record
        return found
    models = {a: runs.ModelRun(a, a, a, {"status": "complete"}, records(a)) for a in ("qwen4", "flint")}
    info = {"run_id": f"{ROLE}-scenes-20270101T000000Z", "suite": "scenes", "status": "complete", "started_at": "2027-01-01T00:00:00",
            "ollama_hostname": "Hercules", "models": {a: a for a in models}}
    return runs.Run(info["run_id"], ROLE, "scenes", info, planned, models)


def compute(run):
    role = model.load_role(ROLE)
    f = facts.compute(role, [run])
    return f, report.render_blocks(f, role, [])


def test_report_counts_checks(run):
    f, blocks = compute(run)
    rows = {(r["alias"], r["direction"]): r for r in f["translations"]}
    assert len(rows) == 14  # six directions and the total, twice
    clean, flawed = rows["qwen4", "all"], rows["flint", "all"]
    assert clean["passed"] == clean["planned"] == flawed["planned"] and clean["clean_scenes"] == 24
    assert flawed["clean_scenes"] == 22 and rows["flint", "zh→en"]["planned"] - rows["flint", "zh→en"]["passed"] == 1
    assert sum(planned for _, planned in clean["kinds"].values()) == clean["planned"]
    assert "| 24/24 |" in blocks["glance"] and "ja→zh" in blocks["glance"] and "Blind review" not in blocks["glance"]
    assert "吃醋: jealous" in blocks["results"] and "&lt;b>drinking vinegar" in blocks["results"]


@pytest.fixture
def scratch(run, tmp_path, monkeypatch):
    """Pages and ratings go to a scratch folder, and the made-up run is found by its id."""
    folder = tmp_path / ROLE
    folder.mkdir()
    monkeypatch.setattr(review, "PAGES", tmp_path / "pages")
    monkeypatch.setattr(review, "find", lambda run_id: run)
    monkeypatch.setattr(review.publish, "home", lambda name: folder)
    return tmp_path


def test_the_page_is_blind(run):
    html = review.page(run)
    data = json.loads(re.search(r'id="data">(.*?)</script>', html, re.DOTALL)[1])
    assert len(data["items"]) == 24 and "qwen" not in html and "flint" not in html
    versions = {i["id"]: set(i["versions"]) for i in data["items"]}
    assert versions[next(t["id"] for t in run.trials if t["case"] == "novel-en-tide-to-ja")] == {"A"}  # the failed request is left out
    assert len({tuple(review.letters(run, t).values()) for t in run.trials}) > 2  # the order changes
    assert "drinking vinegar" in html and "<b>drinking" not in html


def test_ratings_come_back_under_the_model_names(run, scratch, capsys):
    assert cli.main(["review", run.run_id]) == 0 and (scratch / "pages" / f"{run.run_id}.html").is_file()
    def by_line(trial, alias):
        return [5 if alias == "qwen4" else 3] * (len(trial["expected"]["lines"]) - 1) + [3]
    scores = {t["id"]: {letter: by_line(t, alias) for letter, alias in review.letters(run, t).items()} for t in run.trials}
    first = run.trials[0]["id"]
    scores[first]["A"][0] = None  # not finished, so left out
    saved = scratch / "ratings.json"
    saved.write_text(json.dumps({"run_id": run.run_id, "ratings": scores}))
    assert cli.main(["review", run.run_id, "--ratings", str(saved)]) == 0
    assert "23 of 24 scenes have a score for every line" in capsys.readouterr().out
    assert cli.main(["review", run.run_id, "--ratings", str(saved)]) == 2 and "--replace" in capsys.readouterr().err

    rows = {r["alias"]: r for r in review.rows(scratch / ROLE, run)}
    # The scene that flint failed has nothing to compare with, so it does not count for qwen4 either.
    counted = [len(t["expected"]["lines"]) for t in run.trials if t["id"] != first and t["case"] != "novel-en-tide-to-ja"]
    average = round(sum((5 * (n - 1) + 3) / n for n in counted) / len(counted), 2)  # scenes weigh the same, however long
    assert (rows["qwen4"]["rated"], rows["qwen4"]["mean"], rows["qwen4"]["top"]) == (22, average, 22)
    assert (rows["flint"]["rated"], rows["flint"]["mean"], rows["flint"]["top"]) == (22, 3, 0)
    assert len(rows["flint"]["by_direction"]) == 6


def test_reviews_reach_the_report(run, monkeypatch):
    row = {"run_id": run.run_id, "alias": "qwen4", "rated": 2, "mean": 4.5, "top": 1, "by_direction": {"ja→zh": 4.5},
           "by_hand": 16, "lines": 16, "judges": {}}
    monkeypatch.setattr(review, "rows", lambda folder, run: [row])
    f, blocks = compute(run)
    assert f["reviews"] == [row] and "| 2 | 4.50 | 1/2 | 4.50 |" in blocks["glance"]


@pytest.mark.parametrize("change", [{"run_id": "other"}, {"ratings": {}}, {"ratings": {"nope": {"A": 1}}},
                                    {"ratings": {"FIRST": {"A": 4}}}, {"ratings": {"FIRST": {"Z": [1] * 8}}}, {"ratings": {"FIRST": {"A": [6] * 8}}},
                                    {"ratings": {"FIRST": {"A": [True] * 8}}}, {"ratings": {"FIRST": {"A": [5] * 7}}},
                                    {"ratings": {"FIRST": {"A": [None] * 8}}}])
def test_bad_ratings_are_refused(run, change):
    data = {"run_id": run.run_id, "ratings": {}, **change}
    data["ratings"] = {run.trials[0]["id"] if k == "FIRST" else k: v for k, v in data["ratings"].items()}
    with pytest.raises(review.ReviewError):
        review.read_ratings(run, data)


def test_a_left_out_line_scores_one(run):
    trial = run.trials[0]
    message = run.models["flint"].records[trial["id"]]["response"]["message"]
    message["content"] = message["content"].replace("[2]", "[99]")
    scores = {letter: [None if alias == "flint" and n == 1 else 4 for n in range(8)] for letter, alias in review.letters(run, trial).items()}
    ratings = review.read_ratings(run, {"run_id": run.run_id, "ratings": {trial["id"]: scores}})
    assert review.combine(run, {"ratings": ratings})[trial["id"]] == {"flint": [4, 1, 4, 4, 4, 4, 4, 4], "qwen4": [4] * 8}


# --- judges -----------------------------------------------------------------------

def judge_reply(item, score, note=False):
    scores = {letter: [score] * len(item["lines"]) for letter in item["versions"]}
    return "Here it is:\n```json\n" + json.dumps({"scores": scores, "notes": {"A1": "too stiff"} if note else {}}) + "\n```"


def test_judges_score_first_and_your_scores_win(run, scratch, monkeypatch, capsys):
    items = {judge.prompt(i): i for i in review.items(run)}
    assert not any(name in text for text in items for name in ("qwen", "flint"))
    monkeypatch.setattr(judge, "ask", lambda model, text: judge_reply(items[text], {"x/one": 2, "x/two": 5}[model], note=True))
    for name in ("x/one", "x/two"):
        assert cli.main(["review", run.run_id, "--judge", name]) == 0
    assert cli.main(["review", run.run_id, "--judge", "x/one"]) == 2 and "scores from one" in capsys.readouterr().err

    trial = run.trials[0]
    letter = next(k for k, alias in review.letters(run, trial).items() if alias == "qwen4")
    saved = scratch / "ratings.json"
    saved.write_text(json.dumps({"run_id": run.run_id, "ratings": {trial["id"]: {letter: [4, *[None] * 7]}}}))
    assert cli.main(["review", run.run_id, "--ratings", str(saved)]) == 0
    stored = review.load(scratch / ROLE / "reviews" / f"{run.run_id}.json")
    assert set(stored["judges"]) == {"one", "two"}
    assert review.combine(run, stored)[trial["id"]] == {"qwen4": [4, *[3.5] * 7], "flint": [3.5] * 8}
    rows = {r["alias"]: r for r in review.rows(scratch / ROLE, run)}
    assert rows["qwen4"]["by_hand"] == 1 and rows["flint"]["by_hand"] == 0 and rows["flint"]["judges"] == {"one": 2, "two": 5}

    html = review.page(run, stored)
    item = json.loads(re.search(r'id="data">(.*?)</script>', html, re.DOTALL)[1])["items"][0]
    assert item["judges"]["one"][letter] == [2] * 8 and item["notes"]["two"]["A"] == {"1": "too stiff"}
    assert "qwen" not in html and "flint" not in html


def test_a_judge_goes_on_where_it_stopped(run, tmp_path, monkeypatch):
    items, asked = review.items(run)[:3], []

    def ask(model, text):
        item = next(i for i in items if judge.prompt(i) == text)
        asked.append(item["id"])
        return "sorry" if item is items[1] and len(asked) < 5 else judge_reply(item, 4)
    monkeypatch.setattr(judge, "ask", ask)
    monkeypatch.setattr(judge, "WORKERS", 1)
    with pytest.raises(judge.JudgeError, match="1 of 3 scenes failed"):
        judge.run("m", items, tmp_path, log=lambda m: None)
    assert len(asked) == 4  # the bad reply was tried twice
    assert len(judge.run("m", items, tmp_path, log=lambda m: None)["ratings"]) == 3 and asked[4:] == [items[1]["id"]]


def test_a_judge_must_score_everything(run):
    trial = run.trials[0]
    scores = {letter: [4] * 8 for letter in review.letters(run, trial)}
    with pytest.raises(review.ReviewError, match="did not score all"):
        review.read_judge(run, {"run_id": run.run_id, "ratings": {trial["id"]: scores}})


def test_other_runs_cannot_be_reviewed():
    with pytest.raises(review.ReviewError, match="no run"):
        review.find("nope-20270101T000000Z")
