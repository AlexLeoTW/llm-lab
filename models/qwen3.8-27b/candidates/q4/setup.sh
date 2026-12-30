#!/usr/bin/env bash
# Qwen3.8 27B Q4_K_M from the Ollama library, with its MTP layer and vision projector.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull qwen3.8:27b-mtp-q4_K_M
