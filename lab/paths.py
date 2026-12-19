"""Repository locations."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RUNS = ROOT / "runs"  # raw, git-ignored run directories on the Ollama host
