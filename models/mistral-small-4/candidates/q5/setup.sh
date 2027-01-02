#!/usr/bin/env bash
# Unsloth UD-Q5_K_M from Hugging Face.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed mistral-small-4:119b-2603-ud-q5-k-m && exit 0

hf_download unsloth/Mistral-Small-4-119B-2603-GGUF bd93c721735aa32c035c0f19e738cb3371fd56ff \
    "UD-Q5_K_M/Mistral-Small-4-119B-2603-UD-Q5_K_M-*-of-00003.gguf" imports/mistral-small-4/bd93c721735aa32c035c0f19e738cb3371fd56ff
create mistral-small-4:119b-2603-ud-q5-k-m "$here/Modelfile"
