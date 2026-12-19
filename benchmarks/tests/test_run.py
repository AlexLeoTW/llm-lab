"""Regression tests for runner preflight."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.profiles import ROOT, load_profile


class RunPreflightTests(unittest.TestCase):
    def test_comparison_with_missing_candidate_stops_before_inference(self):
        profile_name = "qwen3.8-flash-next"
        models = load_profile(profile_name)["models"]
        urls = []

        def mock_urlopen(request, timeout):
            endpoint = request.full_url.rsplit("/", 1)[-1]
            urls.append(endpoint)
            responses = {
                "version": {"version": "mock"},
                "tags": {
                    "models": [
                        {"name": tag, "digest": alias}
                        for alias, tag in models.items() if alias != "iq4"
                    ],
                },
            }
            return StringIO(json.dumps(responses[endpoint]))

        runner = ROOT / "benchmarks" / "run.py"
        with TemporaryDirectory() as temp:
            out = Path(temp) / "qwen-quick"
            argv = [str(runner), profile_name, "--suite", "quick", "--out", str(out)]
            with (
                patch.object(sys, "path", [str(runner.parent), *sys.path]),
                patch.object(sys, "argv", argv),
                patch("urllib.request.urlopen", side_effect=mock_urlopen),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()) as stderr,
                self.assertRaises(SystemExit) as error,
            ):
                run_path(str(runner), run_name="__main__")
            self.assertEqual(error.exception.code, 1)
            self.assertIn(f"./setup_candidates.sh {profile_name} iq4", stderr.getvalue())
            manifest = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["missing_models"], {"iq4": models["iq4"]})
            self.assertEqual(urls, ["version", "tags"])
