#!/usr/bin/env bash
# Tev1 0.8B, a decision model, from the Ollama library.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull tev1:0.8b
