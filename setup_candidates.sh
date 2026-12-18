#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h || $# -eq 0 ]]; then
    printf 'Usage: %s PROFILE [ALIAS ...]\nInstall all or selected benchmark candidates in the running Ollama Compose service.\n' "$0"
    if (( $# == 0 )); then
        exit 2
    fi
    exit 0
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
models=$(python3 benchmarks/profiles.py "$@")
docker compose exec -T ollama ollama list >/dev/null
status=0
while IFS= read -r model; do
    case "$model" in
        qwen3.8-flash-next:ud-iq4-xs) quantization=UD-IQ4_XS ;;
        qwen3.8-flash-next:ud-iq3-xxs) quantization=UD-IQ3_XXS ;;
        *) quantization= ;;
    esac
    if [[ -n $quantization ]]; then
        if ! bash scripts/setup-qwen-gguf.sh "$model" "$quantization"; then
            printf 'Import failed: %s\n' "$model" >&2
            status=1
        fi
        continue
    fi
    if docker compose exec -T ollama ollama show "$model" >/dev/null 2>&1; then
        printf 'Already installed: %s\n' "$model"
    elif ! docker compose exec -T ollama ollama pull "$model"; then
        printf 'Pull failed: %s\n' "$model" >&2
        status=1
    fi
done <<< "$models"
exit "$status"
