#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Usage: %s\nInstall the selected model in the running Ollama Compose service.\n' "$0"
    exit 0
fi
if (( $# != 0 )); then
    printf 'Usage: %s\n' "$0" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
model=hf.co/unsloth/flint-v1.1-GGUF:Q8_0
docker compose exec -T ollama ollama list >/dev/null
if docker compose exec -T ollama ollama show "$model" >/dev/null 2>&1; then
    printf 'Already installed: %s\n' "$model"
else
    docker compose exec -T ollama ollama pull "$model"
fi
