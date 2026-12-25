#!/usr/bin/env bash
# Liquid AI D1 3B Q8_0, a decision model, from the Ollama library.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

pull d1:3b-q8_0
