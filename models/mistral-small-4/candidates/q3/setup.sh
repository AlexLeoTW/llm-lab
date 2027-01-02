#!/usr/bin/env bash
# Unsloth UD-Q3_K_S from Hugging Face.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed mistral-small-4:119b-2603-ud-q3-k-s && exit 0

hf_download unsloth/Mistral-Small-4-119B-2603-GGUF bd93c721735aa32c035c0f19e738cb3371fd56ff \
    Mistral-Small-4-119B-2603-UD-Q3_K_S.gguf imports/mistral-small-4/bd93c721735aa32c035c0f19e738cb3371fd56ff/UD-Q3_K_S
create mistral-small-4:119b-2603-ud-q3-k-s "$here/Modelfile"
