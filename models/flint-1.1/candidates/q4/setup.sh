#!/usr/bin/env bash
# Flint 1.1 Q4_K_M from the Ollama library.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull flint-1.1:40b-a2b-q4_K_M
