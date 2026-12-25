#!/usr/bin/env bash
# agent tag on top of the ud8 candidate: num_ctx 262144, num_predict 40960, temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repeat_penalty 1.0, draft_num_predict 2.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

"$here/../../candidates/ud8/setup.sh"
create qwen4:ud-q8-k-xl-agent "$here/Modelfile"
