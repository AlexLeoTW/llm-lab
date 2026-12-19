"""Exercise candidate setup with a mock Docker Compose command."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from benchmarks.profiles import ROOT, load_profile


class SetupCandidatesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        scratch = Path(directory.name)
        self.log = scratch / "docker.log"
        self.delays = scratch / "sleep.log"
        installed = scratch / "installed"
        installed.touch()
        self.models = load_profile("flint-v1.1")["models"]
        docker = scratch / "docker"
        docker.write_text(
            r"""#!/bin/sh
cat >/dev/null
printf '%s\n' "$*" >> "$MOCK_DOCKER_LOG"
case "$6" in
    list)
        printf 'NAME ID SIZE MODIFIED\n'
        cat "$MOCK_INSTALLED"
        ;;
    show) exit 1 ;;
    pull)
        printf 'pulling manifest\n'
        case "$MOCK_PULL_MODE" in
            eof-once)
                count=$(grep -Fc " ollama pull $7" "$MOCK_DOCKER_LOG")
                if [ "$count" -eq 1 ]; then
                    printf 'Error: max retries exceeded: EOF\n' >&2
                    exit 1
                fi
                ;;
            eof-always)
                printf 'Error: max retries exceeded: unexpected EOF\n' >&2
                exit 1
                ;;
            unauthorized)
                printf 'Error: pull model manifest: 401 Unauthorized\n' >&2
                exit 1
                ;;
        esac
        if [ "$MOCK_PULL_MODE" != no-install ]; then
            printf '%s digest 1GB now\n' "$7" >> "$MOCK_INSTALLED"
        fi
        ;;
esac
""",
            encoding="utf-8",
        )
        docker.chmod(0o755)
        sleep = scratch / "sleep"
        sleep.write_text(
            "#!/bin/sh\nprintf '%s\\n' \"$1\" >> \"$MOCK_SLEEP_LOG\"\n",
            encoding="utf-8",
        )
        sleep.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{scratch}:{os.environ['PATH']}",
            "MOCK_DOCKER_LOG": str(self.log),
            "MOCK_SLEEP_LOG": str(self.delays),
            "MOCK_INSTALLED": str(installed),
        }

    def run_setup(self, *aliases, mode="success"):
        return subprocess.run(
            ["bash", "./setup_candidates.sh", "flint-v1.1", *aliases],
            cwd=ROOT,
            input="",
            capture_output=True,
            text=True,
            env={**self.env, "MOCK_PULL_MODE": mode},
            timeout=10,
        )

    def pulls(self):
        return [
            line.partition(" ollama pull ")[2]
            for line in self.log.read_text(encoding="utf-8").splitlines()
            if " ollama pull " in line
        ]

    def test_checks_every_candidate_when_docker_reads_stdin(self):
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.pulls(), list(self.models.values()))

    def test_retries_eof_and_then_succeeds(self):
        result = self.run_setup("q6", mode="eof-once")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.pulls(), [self.models["q6"]] * 2)
        self.assertIn("Error: max retries exceeded: EOF", result.stdout)
        self.assertIn("Retry 1 of 3", result.stderr)

    def test_stops_after_three_retries(self):
        result = self.run_setup("q6", mode="eof-always")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.pulls(), [self.models["q6"]] * 4)
        self.assertEqual(self.delays.read_text(encoding="utf-8").splitlines(), ["2", "4", "6"])
        self.assertIn("Pull failed:", result.stderr)

    def test_does_not_retry_other_errors(self):
        result = self.run_setup("q6", "q8", mode="unauthorized")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.pulls(), [self.models["q6"], self.models["q8"]])
        self.assertIn("401 Unauthorized", result.stdout)
        self.assertFalse(self.delays.exists())

    def test_fails_when_tag_is_missing_after_successful_pull(self):
        result = self.run_setup("q8", mode="no-install")
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"Missing from Ollama after setup: {self.models['q8']}", result.stderr)
