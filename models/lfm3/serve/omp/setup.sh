#!/usr/bin/env bash
# omp tag on top of the qad candidate: num_ctx 32768, stop </title>.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

"$here/../../candidates/qad/setup.sh"
create lfm3:1.7b-qad-q4_0-omp "$here/Modelfile"
