#!/usr/bin/env bash
# Flint 1.1 Q8_0 from Unsloth, at the revision benchmarked: the file's SHA-256 is
# the pinned weights blob. The template comes from the GGUF, as it did for the
# hf.co/unsloth/flint-v1.1-GGUF:Q8_0 tag the archived runs used; the stop
# parameters repeat what that tag set.
# Downloads the file at a pinned revision into ollama_data/imports/flint-1.1/3a53d35c54c9cc25c24d535df4d262e10ab04b33.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed flint-1.1:unsloth-q8_0 && exit 0

hf_download unsloth/flint-v1.1-GGUF 3a53d35c54c9cc25c24d535df4d262e10ab04b33 \
    flint-v1.1-Q8_0.gguf imports/flint-1.1/3a53d35c54c9cc25c24d535df4d262e10ab04b33
create flint-1.1:unsloth-q8_0 "$here/Modelfile"
