import pytest

from lab.compare import compare, compare_run, interval
from lab.runs import ModelRun, Run


def answer(right):
    return {"response": {"done": True, "message": {"content": "1" if right else "0"}}}


def make(results, repeats=1, sizes=None):
    """results: alias -> one bool, or None for a missing record, per trial (repeats are adjacent)."""
    count = len(next(iter(results.values())))
    trials = [{"id": f"t{i // repeats}-32768-r{i % repeats + 1}", "case": f"t{i // repeats}", "kind": "coding",
               "context": 32768, "expected": 1, "answer_format": "json"} for i in range(count)]
    models = {a: ModelRun(a, a, a, {"manifest": {"size": (sizes or {}).get(a, 1)}},
                          {t["id"]: answer(v) for t, v in zip(trials, values) if v is not None})
              for a, values in results.items()}
    return Run("run", "x", "s", {}, trials, models)


def test_ties_are_inconclusive_not_equal():
    row = compare(make({"a": [True] * 14, "b": [True] * 14}), "a", "b")
    assert row["difference_points"] == 0 and row["verdict"] == "no measurable difference"
    assert row["ci95_points"] == [-17.3, 17.3]


def test_clear_loss_and_gain():
    run = make({"a": [False] * 30 + [True] * 70, "b": [True] * 95 + [False] * 5})
    row = compare(run, "a", "b")
    assert (row["tasks_better"], row["tasks_worse"], row["difference_points"]) == (5, 30, -25.0)
    assert row["verdict"] == "worse" and compare(run, "b", "a")["verdict"] == "better"


def test_repeats_do_not_add_tasks():
    once = compare(make({"a": [False] * 3 + [True] * 7, "b": [True] * 10}), "a", "b")
    thrice = compare(make({"a": [False] * 9 + [True] * 21, "b": [True] * 30}, repeats=3), "a", "b")
    assert once == thrice and once["tasks"] == 10


def test_partial_repeats_count_as_fractions():
    row = compare(make({"a": [True, False, True, True], "b": [True] * 4}, repeats=2), "a", "b")
    assert (row["tasks"], row["tasks_worse"], row["difference_points"]) == (2, 1, -25.0)


def test_missing_responses_are_left_out_for_both():
    row = compare(make({"a": [None, True], "b": [False, True]}), "a", "b")
    assert row["tasks"] == 1 and row["skipped_trials"] == 1 and row["difference_points"] == 0
    assert compare(make({"a": [None], "b": [True]}), "a", "b") is None


def test_reference_is_the_largest_build():
    run = make({a: [True] * 5 for a in "abc"}, sizes={"a": 1, "b": 3, "c": 2})
    assert [(r["alias"], r["reference"]) for r in compare_run(run, ["a", "b", "c"])] == [("a", "b"), ("c", "b")]
    assert compare_run(make({"a": [True] * 5}), ["a"]) == []
    assert compare_run(make({a: [True] * 4 for a in "ab"}), ["a", "b"]) == []


@pytest.mark.parametrize("args", [(0, 0, 1), (1, 0, 1), (0, 150, 150)])
def test_interval_is_ordered_and_bounded(args):
    low, high = interval(*args)
    assert -1 <= low < high <= 1
