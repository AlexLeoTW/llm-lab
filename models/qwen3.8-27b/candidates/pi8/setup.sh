#!/usr/bin/env bash
# Qwen3.8 27B think-pi Q8_0 from Harness Hub.
# Pulls the GGUF, then rebuilds it with the renderer and parser of Ollama's own qwen3.8 tags.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed qwen3.8:27b-think-pi-q8_0 && exit 0

pull hf.co/harness-hub/Qwen3.8-27B-think-pi-adapted-GGUF:Q8_0
create_from qwen3.8:27b-think-pi-q8_0 hf.co/harness-hub/Qwen3.8-27B-think-pi-adapted-GGUF:Q8_0 "$here/Modelfile"
