#!/usr/bin/env bash
# Flint 1.0 NVFP4 from the Ollama library (historical baseline).
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull flint:40b-a2b-gguf-nvfp4
