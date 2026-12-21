#!/usr/bin/env bash
# Qwen3.8 Flash Next UD-IQ3_XXS from Unsloth, split into four GGUF shards.
# This is the revision benchmarked: the shard SHA-256s match the installed tag's layers.
# Downloads the shards at a pinned revision into ollama_data/imports/qwen3.8-flash-next/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-IQ3_XXS.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed qwen3.8-flash-next:ud-iq3-xxs && exit 0

hf_download unsloth/Qwen3.8-Flash-Next-GGUF f5d175de2cf7f720d45d6064019a81fcf056e986 \
    "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-*-of-00004.gguf" imports/qwen3.8-flash-next/f5d175de2cf7f720d45d6064019a81fcf056e986
create qwen3.8-flash-next:ud-iq3-xxs "$here/Modelfile"
