#!/usr/bin/env bash
# Gemma4 E4B Q4_K_M from the Ollama library.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull gemma4:e4b-it-q4_K_M
