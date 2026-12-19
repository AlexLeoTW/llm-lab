#!/usr/bin/env bash
# Inkling 2 Mini IQ4_NL from the Ollama library. Ships with the inkling2 renderer, parser, and DFlash drafter.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull inkling-2-mini:26b-a5b-iq4_NL
