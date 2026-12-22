#!/usr/bin/env bash
# Muse Glimmer 1.5 INT4 (QAD) as Q4_K from the Ollama library: Meta's own GGUF, vision projector, and DFlash-2 drafter.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull muse-glimmer-1.5:30b-q4_K
