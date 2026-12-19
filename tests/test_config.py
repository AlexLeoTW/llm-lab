import pytest

from lab import cases, model, trials


@pytest.mark.parametrize("name", model.families())
def test_every_family_loads_and_expands(name):
    family = model.load(name)
    assert family.candidates
    for suite in family.suites.values():
        built = trials.build(family, suite)
        assert built
        assert all(t["payload"]["options"]["num_ctx"] in {c for b in suite.blocks for c in b.contexts} for t in built)


def test_families_found():
    assert {"flint-1.1", "inkling-2-mini", "qwen3.8-flash-next"} <= set(model.families())


def test_unknown_candidate_lists_choices():
    family = model.load("flint-1.1")
    with pytest.raises(model.ConfigError, match="Choose from: q4"):
        family.pick(["q5"])


def test_unknown_case_set_is_rejected(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "model.toml").write_text('''
family = "x"
[candidates.a]
tag = "a:latest"
[suites.s]
candidates = ["a"]
blocks = [{ cases = "nope", contexts = [8192], output = 16 }]
''')
    with pytest.raises(model.ConfigError, match="unknown case set 'nope'"):
        model.load("x", root=tmp_path)


def test_family_name_must_match_folder(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "model.toml").write_text('family = "y"\n[candidates.a]\ntag = "a"\n')
    with pytest.raises(model.ConfigError, match="folder name"):
        model.load("x", root=tmp_path)


def test_suite_max_context():
    assert model.load("flint-1.1").suites["long"].max_context == 262144


def test_retrieval_respects_max_input():
    small = cases.SETS["retrieval"](262144, 8192, 1, {"max_input": 4096})[0]
    large = cases.SETS["retrieval"](262144, 8192, 1, {})[0]
    assert len(small.prompt) < len(large.prompt) / 10
