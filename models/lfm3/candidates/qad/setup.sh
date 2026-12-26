#!/usr/bin/env bash
# LFM3 1.7B Q4_0 (QAD) from the Ollama library.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull lfm3:1.7b-qad-q4_0
