#!/usr/bin/env bash
# Qwen3.8 27B UD-Q4_K_XL from Unsloth. The MTP layer is in this file, so it needs no separate drafter.
# Text only: the vision projector is left out because no suite sends images.
# Downloads at a pinned revision into ollama_data/imports/qwen3.8-27b/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/UD-Q4_K_XL.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed qwen3.8:27b-ud-q4-k-xl && exit 0

hf_download unsloth/Qwen3.8-27B-GGUF 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 \
    Qwen3.8-27B-UD-Q4_K_XL.gguf imports/qwen3.8-27b/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/UD-Q4_K_XL
create qwen3.8:27b-ud-q4-k-xl "$here/Modelfile"
