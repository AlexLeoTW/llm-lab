#!/usr/bin/env bash
# Coding-agent tag on top of the q8 candidate: 256K context, output capped at
# 32,768 tokens because Q8 can loop, and Flint's recommended agent sampling.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

"$here/../../candidates/q8/setup.sh"
create flint-1.1:40b-a2b-q8-agent "$here/Modelfile"
