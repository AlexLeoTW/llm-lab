#!/usr/bin/env bash
# Flint 1.1 UD-Q6_K_XL from Unsloth on Hugging Face.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull hf.co/unsloth/flint-v1.1-GGUF:UD-Q6_K_XL
