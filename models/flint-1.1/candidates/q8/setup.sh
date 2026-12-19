#!/usr/bin/env bash
# Flint 1.1 Q8_0 from Unsloth on Hugging Face.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull hf.co/unsloth/flint-v1.1-GGUF:Q8_0
