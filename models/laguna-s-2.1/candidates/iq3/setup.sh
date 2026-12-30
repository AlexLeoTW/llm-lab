#!/usr/bin/env bash
# Laguna S 2.1 UD-IQ3_S from Unsloth, a single GGUF file.
# Downloads at a pinned revision into ollama_data/imports/laguna-s-2.1/750f92f90cf54159c4d7a610cb7b3e74498e75c6/UD-IQ3_S.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed laguna-s-2.1:ud-iq3-s && exit 0

hf_download unsloth/Laguna-S-2.1-GGUF 750f92f90cf54159c4d7a610cb7b3e74498e75c6 \
    Laguna-S-2.1-UD-IQ3_S.gguf imports/laguna-s-2.1/750f92f90cf54159c4d7a610cb7b3e74498e75c6/UD-IQ3_S
create laguna-s-2.1:ud-iq3-s "$here/Modelfile"
