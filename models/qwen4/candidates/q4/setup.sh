#!/usr/bin/env bash
# Qwen4 35B-A3B Q4_K_M from the Ollama library, with its vision projector and MTP head.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull qwen4:35b-a3b-q4_K_M
