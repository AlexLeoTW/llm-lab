#!/usr/bin/env bash
# agent tag on top of the q4 candidate: num_ctx 262144, num_predict 32768, temperature 1.0, top_p 0.95, top_k 64, min_p 0.0, repeat_penalty 1.0, draft_num_predict 4.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

"$here/../../candidates/q4/setup.sh"
create muse-glimmer-1.5:30b-q4_k-agent "$here/Modelfile"
