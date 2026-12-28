"""omp/models.yml is written by hand; it must follow the served tags."""

import re

from lab import model, scaffold
from lab.paths import ROOT

ENTRY = re.compile(r'^      "([^"]+)":\n((?:        .*\n)+)', re.MULTILINE)


def field(body: str, key: str) -> str | None:
    match = re.search(rf"^ +{key}: *([^#\n]+?) *(?:#.*)?$", body, re.MULTILINE)
    return match and match[1]


def test_omp_models_match_the_served_tags():
    entries = dict(ENTRY.findall((ROOT / "omp" / "models.yml").read_text()))
    served = {s.tag: (family, s) for family in map(model.load, model.families()) for s in family.serve.values()}
    assert set(entries) == set(served), "add or remove entries in omp/models.yml to match docs/models.md"
    for tag, (family, serve) in served.items():
        body = entries[tag]
        params = dict(scaffold.modelfile_params((serve.path / "Modelfile").read_text()))
        assert field(body, "contextWindow") == params["num_ctx"], tag
        limit = int(params.get("num_predict", -1))
        assert limit < 0 or int(field(body, "maxTokens")) <= limit, tag
        think = {suite.think for suite in family.suites.values() if serve.candidate in suite.candidates}
        level = field(body, "defaultLevel")
        # Without a level, the model's default counts, or thinking that is only switched on or off.
        assert level in think if level else think & {"auto", "on", "off"}, tag
        assert field(body, "reasoning") == "true", tag  # OMP only sends a thinking setting to these
