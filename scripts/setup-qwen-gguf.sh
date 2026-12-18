#!/usr/bin/env bash
set -euo pipefail

model=$1
quantization=$2
revision=f547710bbef973955bfaeaa89ad8e31ccae9e67c
import_path="imports/qwen3.8-flash-next/$revision"

ollama() {
    docker compose exec -T ollama ollama "$@"
}

if current=$(ollama show --modelfile "$model" 2>/dev/null); then
    if grep -Fxq 'RENDERER qwen3.8' <<< "$current" && grep -Fxq 'PARSER qwen3.5' <<< "$current"; then
        printf 'Already configured: %s\n' "$model"
        exit 0
    fi
    printf 'Updating renderer and parser for %s using existing weights\n' "$model"
    source="$model"
else
    if ! command -v hf >/dev/null; then
        printf 'Install the Hugging Face CLI (hf) to download %s.\n' "$quantization" >&2
        exit 1
    fi
    prefix="$quantization/Qwen3.8-Flash-Next-$quantization"
    shards="$prefix-*-of-00003.gguf"
    hf download unsloth/Qwen3.8-Flash-Next-GGUF --revision "$revision" \
        --include "$shards" --local-dir "ollama_data/$import_path"
    for part in 00001 00002 00003; do
        shard="ollama_data/$import_path/$prefix-$part-of-00003.gguf"
        if [[ ! -s $shard ]]; then
            printf 'Missing GGUF shard: %s\n' "$shard" >&2
            exit 1
        fi
    done
    source="/root/.ollama/$import_path/$shards"
fi

docker compose exec -T ollama sh -eu -c '
    modelfile=$(mktemp)
    trap "rm -f \"\$modelfile\"" EXIT
    cat > "$modelfile"
    ollama create "$1" --file "$modelfile"
' sh "$model" <<EOF
FROM $source
RENDERER qwen3.8
PARSER qwen3.5
PARAMETER temperature 1.0
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0.0
PARAMETER presence_penalty 0.0
PARAMETER repeat_penalty 1.0
EOF

ollama show "$model"
