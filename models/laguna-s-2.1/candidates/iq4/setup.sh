#!/usr/bin/env bash
# Laguna S 2.1 UD-IQ4_XS from Unsloth, split into three GGUF shards.
# Downloads at a pinned revision into ollama_data/imports/laguna-s-2.1/750f92f90cf54159c4d7a610cb7b3e74498e75c6/UD-IQ4_XS.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed laguna-s-2.1:ud-iq4-xs && exit 0

hf_download unsloth/Laguna-S-2.1-GGUF 750f92f90cf54159c4d7a610cb7b3e74498e75c6 \
    "UD-IQ4_XS/Laguna-S-2.1-UD-IQ4_XS-*-of-00003.gguf" imports/laguna-s-2.1/750f92f90cf54159c4d7a610cb7b3e74498e75c6
create laguna-s-2.1:ud-iq4-xs "$here/Modelfile"
