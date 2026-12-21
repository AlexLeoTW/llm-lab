#!/usr/bin/env bash
# Qwen3.8 Flash Next UD-IQ4_XS from Unsloth, split into three GGUF shards.
# Downloads the shards at a pinned revision into ollama_data/imports/qwen3.8-flash-next/f547710bbef973955bfaeaa89ad8e31ccae9e67c/UD-IQ4_XS.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed qwen3.8-flash-next:ud-iq4-xs && exit 0

hf_download unsloth/Qwen3.8-Flash-Next-GGUF f547710bbef973955bfaeaa89ad8e31ccae9e67c \
    "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-*-of-00003.gguf" imports/qwen3.8-flash-next/f547710bbef973955bfaeaa89ad8e31ccae9e67c
create qwen3.8-flash-next:ud-iq4-xs "$here/Modelfile"
