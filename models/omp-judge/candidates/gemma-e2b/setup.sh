#!/usr/bin/env bash
# Gemma4 E2B Q8_0 from the Ollama library.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull gemma4:e2b-it-q8_0
