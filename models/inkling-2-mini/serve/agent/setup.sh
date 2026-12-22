#!/usr/bin/env bash
# agent tag on top of the iq4 candidate: num_ctx 262144, num_predict -1, temperature 1.0, top_p 1.0, top_k 0, min_p 0.0, repeat_penalty 1.0, draft_num_predict 4.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

"$here/../../candidates/iq4/setup.sh"
create inkling-2-mini:26b-a5b-iq4_nl-agent "$here/Modelfile"
