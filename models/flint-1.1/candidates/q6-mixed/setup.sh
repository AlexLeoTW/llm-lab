#!/usr/bin/env bash
# Flint 1.1 Q6-Mixed from AtomicChat on Hugging Face.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull hf.co/AtomicChat/Flint-v1.1-GGUF:Flint-v1.1-Q6-Mixed.gguf
