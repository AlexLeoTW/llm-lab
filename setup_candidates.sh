#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h || $# -eq 0 ]]; then
    printf 'Usage: %s PROFILE [ALIAS ...]\nInstall all or selected benchmark candidates in the running Ollama Compose service.\n' "$0"
    if (( $# == 0 )); then
        exit 2
    fi
    exit 0
fi

pull_model() (
    local model=$1 pull_log attempt delay
    local max_retries=3
    pull_log=$(mktemp) || return 1
    trap 'rm -f -- "$pull_log"' EXIT

    for ((attempt = 0; attempt <= max_retries; attempt++)); do
        if docker compose exec -T ollama ollama pull "$model" 2>&1 | tee "$pull_log"; then
            return 0
        fi
        if (( attempt == max_retries )) ||
            ! grep -Eq '(^|[[:space:]])Error: (max retries exceeded: )?(unexpected )?EOF[[:space:]]*$' "$pull_log"; then
            return 1
        fi
        delay=$((2 * (attempt + 1)))
        printf 'Pull ended with EOF for %s. Retry %d of %d in %ds.\n' \
            "$model" "$((attempt + 1))" "$max_retries" "$delay" >&2
        sleep "$delay" || return 1
    done
)

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
models=$(python3 benchmarks/profiles.py "$@")
mapfile -t candidates <<< "$models"
docker compose exec -T ollama ollama list </dev/null >/dev/null
status=0
# Compose can consume stdin while checking or pulling a model.
for model in "${candidates[@]}"; do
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
    elif ! pull_model "$model"; then
        printf 'Pull failed: %s\n' "$model" >&2
        status=1
    fi
done </dev/null
exit "$status"
