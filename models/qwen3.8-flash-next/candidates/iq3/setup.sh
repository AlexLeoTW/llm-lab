#!/usr/bin/env bash
# Qwen3.8 Flash Next UD-IQ3_XXS from Unsloth, split into three GGUF shards.
# Downloads the shards at a pinned revision into ollama_data/imports/qwen3.8-flash-next/f547710bbef973955bfaeaa89ad8e31ccae9e67c/UD-IQ3_XXS.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed qwen3.8-flash-next:ud-iq3-xxs && exit 0

hf_download unsloth/Qwen3.8-Flash-Next-GGUF f547710bbef973955bfaeaa89ad8e31ccae9e67c \
    "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-*-of-00003.gguf" imports/qwen3.8-flash-next/f547710bbef973955bfaeaa89ad8e31ccae9e67c
create qwen3.8-flash-next:ud-iq3-xxs "$here/Modelfile"
