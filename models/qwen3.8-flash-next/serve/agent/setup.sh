#!/usr/bin/env bash
# agent tag on top of the iq3 candidate: num_ctx 262144, num_predict -1.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

"$here/../../candidates/iq3/setup.sh"
create qwen3.8-flash-next:ud-iq3-xxs-agent "$here/Modelfile"
