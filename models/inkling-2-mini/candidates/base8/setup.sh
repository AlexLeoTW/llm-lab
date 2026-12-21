#!/usr/bin/env bash
# Inkling 2 Mini unadapted Q8_0 from ggml-org (control for pi8).
# Pulls the GGUF, then rebuilds it with Ollama's native inkling2 renderer and parser.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed inkling-bench:base8 && exit 0

pull hf.co/ggml-org/Inkling-2-Mini-GGUF:Q8_0
create_from inkling-bench:base8 hf.co/ggml-org/Inkling-2-Mini-GGUF:Q8_0 "$here/Modelfile"
