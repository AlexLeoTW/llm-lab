#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h || $# -eq 0 ]]; then
    printf 'Usage: %s PROFILE [ALIAS ...]\nInstall the default or selected benchmark candidates in the running Ollama Compose service.\n' "$0"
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

ensure_model() {
    if docker compose exec -T ollama ollama show "$1" >/dev/null 2>&1; then
        printf 'Already installed: %s\n' "$1"
    elif ! pull_model "$1"; then
        printf 'Pull failed: %s\n' "$1" >&2
        return 1
    fi
}

import_inkling() {
    local model=$1 source=$2
    if docker compose exec -T ollama ollama show "$model" >/dev/null 2>&1; then
        printf 'Already installed: %s\n' "$model"
        return 0
    fi
    ensure_model "$source" || return 1
    docker compose exec -T ollama sh -eu -c '
        source_modelfile=$(ollama show --modelfile "$2")
        modelfile=$(mktemp)
        trap '\''rm -f -- "$modelfile"'\'' EXIT
        # Ollama emits a FROM for each weights or projector blob.
        printf "%s\n" "$source_modelfile" | grep "^FROM " > "$modelfile"
        cat >> "$modelfile" <<"EOF"
TEMPLATE {{ .Prompt }}
RENDERER inkling2
PARSER inkling2
EOF
        ollama create "$1" --file "$modelfile"
    ' sh "$model" "$source"
}

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
models=$(python3 benchmarks/profiles.py "$@")
mapfile -t candidates <<< "$models"
docker compose exec -T ollama ollama list </dev/null >/dev/null
status=0
# Compose can consume stdin while checking or pulling a model.
for model in "${candidates[@]}"; do
    inkling_source=
    case "$model" in
        qwen3.8-flash-next:ud-iq4-xs) quantization=UD-IQ4_XS ;;
        qwen3.8-flash-next:ud-iq3-xxs) quantization=UD-IQ3_XXS ;;
        *) quantization= ;;
    esac
    case "$model" in
        inkling-bench:ud4) inkling_source=hf.co/unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL ;;
        inkling-bench:ud8) inkling_source=hf.co/unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL ;;
        inkling-bench:base8) inkling_source=hf.co/ggml-org/Inkling-2-Mini-GGUF:Q8_0 ;;
        inkling-bench:pi8) inkling_source=hf.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF:Q8_0 ;;
    esac
    if [[ -n $quantization ]]; then
        if ! bash scripts/setup-qwen-gguf.sh "$model" "$quantization"; then
            printf 'Import failed: %s\n' "$model" >&2
            status=1
        fi
    elif [[ -n $inkling_source ]]; then
        if ! import_inkling "$model" "$inkling_source"; then
            printf 'Import failed: %s\n' "$model" >&2
            status=1
        fi
    elif ! ensure_model "$model"; then
        status=1
    fi
done </dev/null

installed=$(docker compose exec -T ollama ollama list </dev/null | awk 'NR > 1 { print $1 }')
for model in "${candidates[@]}"; do
    if ! grep -Fxiq -- "$model" <<< "$installed"; then
        printf 'Missing from Ollama after setup: %s\n' "$model" >&2
        status=1
    fi
done
exit "$status"
