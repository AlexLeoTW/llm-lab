#!/usr/bin/env bash
# Inkling 2 Mini Pi-adapted Q8_0 from Harness Hub.
# Pulls the GGUF, then rebuilds it with Ollama's native inkling2 renderer and parser.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed inkling-bench:pi8 && exit 0

pull hf.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF:Q8_0
create_from inkling-bench:pi8 hf.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF:Q8_0 "$here/Modelfile"
