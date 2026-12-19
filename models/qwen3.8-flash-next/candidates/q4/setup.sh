#!/usr/bin/env bash
# Qwen3.8 Flash Next Q4_K_M from the Ollama library.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull qwen3.8-flash-next:125b-a6b-q4_K_M
