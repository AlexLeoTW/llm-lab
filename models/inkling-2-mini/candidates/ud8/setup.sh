#!/usr/bin/env bash
# Inkling 2 Mini UD-Q8_K_XL from Unsloth.
# Pulls the GGUF, then rebuilds it with Ollama's native inkling2 renderer and parser.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed inkling-bench:ud8 && exit 0

pull hf.co/unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL
create_from inkling-bench:ud8 hf.co/unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL "$here/Modelfile"
