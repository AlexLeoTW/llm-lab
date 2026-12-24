#!/usr/bin/env bash
# Qwen4 35B-A3B UD-Q6_K_XL from Unsloth, split into two GGUF files: the model with its MTP head,
# and the n-gram table (Q8_0). Adds Unsloth's BF16 vision projector.
# Downloads at a pinned revision into ollama_data/imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q6_K_XL.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed qwen4:ud-q6-k-xl && exit 0

hf_download unsloth/Qwen4-35B-A3B-GGUF 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
    "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-*-of-00002.gguf" imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad
hf_download unsloth/Qwen4-35B-A3B-GGUF 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
    mmproj-BF16.gguf imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q6_K_XL
create qwen4:ud-q6-k-xl "$here/Modelfile"
