#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Usage: %s\nStart Ollama and set up the Flint 1.1 Q8 coding-agent model.\n' "$0"
    exit 0
fi
if (( $# != 0 )); then
    printf 'Usage: %s\n' "$0" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
base_model=$(python3 benchmarks/profiles.py flint-v1.1 q8)
agent_model=flint-1.1:40b-a2b-q8-agent
docker compose version >/dev/null

if [[ ! -e .env && ! -L .env ]] &&
    [[ -z ${OPEN_TERMINAL_API_KEY:-} || -z ${WEBUI_SECRET_KEY:-} ]]; then
    terminal_key=$(openssl rand -hex 32)
    webui_key=$(openssl rand -hex 32)
    (
        umask 077
        set -o noclobber
        printf 'OPEN_TERMINAL_API_KEY=%s\nWEBUI_SECRET_KEY=%s\n' "$terminal_key" "$webui_key" > .env
    )
    unset terminal_key webui_key
    printf 'Created a private .env for Docker Compose.\n'
fi

docker compose up -d --no-deps --no-recreate ollama

wait_for_ollama() {
    local attempt
    for (( attempt = 0; attempt < 30; attempt++ )); do
        if docker compose exec -T ollama ollama list </dev/null >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    printf 'Ollama did not become ready. Check docker compose logs ollama.\n' >&2
    return 1
}
wait_for_ollama

if docker compose exec -T ollama ollama show "$agent_model" </dev/null >/dev/null 2>&1; then
    printf 'Already installed: %s\n' "$agent_model"
else
    ./setup_candidates.sh flint-v1.1 q8

    docker compose exec -T ollama sh -eu -c '
        modelfile=$(mktemp)
        trap '\''rm -f -- "$modelfile"'\'' EXIT
        cat > "$modelfile"
        ollama create "$1" --file "$modelfile"
    ' sh "$agent_model" <<EOF
FROM $base_model
PARAMETER num_ctx 262144
PARAMETER num_predict -1
PARAMETER temperature 1.0
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0.0
PARAMETER repeat_penalty 1.0
EOF
fi

printf 'Agent model ID: %s\n' "$agent_model"
docker compose exec -T ollama ollama show --parameters "$agent_model" </dev/null
