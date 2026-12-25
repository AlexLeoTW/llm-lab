#!/usr/bin/env bash
# Qwen4 35B-A3B UD-Q4_K_XL from Unsloth with the Q8_0 n-gram table instead of its own IQ4_NL one,
# so the three Unsloth candidates share a table. Adds Unsloth's BF16 vision projector.
# The table is the second file of UD-Q6_K_XL, shared with candidate ud6 and downloaded once.
# Downloads at a pinned revision into ollama_data/imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed qwen4:ud-q4-k-xl-ngram-q8 && exit 0

hf_download unsloth/Qwen4-35B-A3B-GGUF 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
    UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad
hf_download unsloth/Qwen4-35B-A3B-GGUF 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
    UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad
hf_download unsloth/Qwen4-35B-A3B-GGUF 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
    mmproj-BF16.gguf imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL
# Ollama groups split files by folder and name, so the table needs this quant's name. A hard link
# takes no space and survives the cleanup of ud6.
docker compose exec -T ollama ln -f \
    /root/.ollama/imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf \
    /root/.ollama/imports/qwen4/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf </dev/null
create qwen4:ud-q4-k-xl-ngram-q8 "$here/Modelfile"
