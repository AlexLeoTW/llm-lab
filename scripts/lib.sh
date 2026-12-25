# Helpers for models/*/candidates/*/setup.sh and models/*/serve/*/setup.sh.
#
# Every function here talks to the Ollama Compose service, from the Compose
# folder that lab/config.py finds (it needs Python 3.11 or newer). Setup
# scripts source this file and then call a few of these lines, so each script
# reads as the exact list of things it changes.

set -euo pipefail

LAB_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
LAB_COMPOSE_DIR=$(cd -- "$LAB_ROOT" && PYTHONPATH=$LAB_ROOT python3 -m lab.config)
cd -- "$LAB_COMPOSE_DIR"

# Run the ollama CLI inside the Compose service.
ollama() {
    docker compose exec -T ollama ollama "$@" </dev/null
}

# installed TAG: succeed if Ollama already has TAG.
installed() {
    ollama show "$1" >/dev/null 2>&1
}

# already_installed TAG: succeed, with a note, if Ollama already has TAG.
# Scripts that build their own tag start with `already_installed TAG && exit 0`,
# so a re-run neither downloads again nor rebuilds the tag from newer weights.
already_installed() {
    installed "$1" || return 1
    printf 'Already installed: %s\n' "$1"
}

# pull TAG: download TAG from a registry (ollama.com or hf.co).
# Skips a tag that is already installed, so a re-run never swaps in newer
# weights than the ones benchmarked. Retries up to three times when the pull
# ends with EOF, so Ollama can resume its download.
pull() {
    local tag=$1 log attempt
    if installed "$tag"; then
        printf 'Already installed: %s\n' "$tag"
        return 0
    fi
    log=$(mktemp)
    for attempt in 1 2 3 4; do
        if ollama pull "$tag" 2>&1 | tee "$log"; then
            rm -f -- "$log"
            return 0
        fi
        if (( attempt == 4 )) || ! grep -Eq 'Error: (max retries exceeded: )?(unexpected )?EOF[[:space:]]*$' "$log"; then
            rm -f -- "$log"
            printf 'Pull failed: %s\n' "$tag" >&2
            return 1
        fi
        printf 'Pull ended with EOF for %s. Retry %d of 3.\n' "$tag" "$attempt" >&2
        sleep $((2 * attempt))
    done
}

# create TAG MODELFILE: build TAG from a Modelfile on this machine.
create() {
    local tag=$1 modelfile=$2
    docker compose exec -T ollama sh -eu -c '
        modelfile=$(mktemp)
        trap "rm -f \"\$modelfile\"" EXIT
        cat > "$modelfile"
        ollama create "$1" --file "$modelfile"
    ' sh "$tag" < "$modelfile"
}

# create_from TAG SOURCE MODELFILE: build TAG from the weight (and projector)
# blobs of the installed SOURCE tag, adding the lines in MODELFILE. SOURCE is
# removed afterwards; TAG keeps the shared blobs.
create_from() {
    local tag=$1 source=$2 modelfile=$3 combined
    combined=$(mktemp)
    # Ollama emits one FROM line per weights or projector blob.
    ollama show --modelfile "$source" | grep '^FROM ' > "$combined"
    grep -v '^#' "$modelfile" >> "$combined"
    create "$tag" "$combined"
    rm -f -- "$combined"
    ollama rm "$source"
}

# hf_download REPO REVISION INCLUDE DIR: download GGUF files from Hugging Face
# into ollama_data/DIR, which the container sees as /root/.ollama/DIR.
hf_download() {
    local repo=$1 revision=$2 include=$3 dir=$4
    command -v hf >/dev/null || { printf 'Install the Hugging Face CLI (hf).\n' >&2; return 1; }
    hf download "$repo" --revision "$revision" --include "$include" --local-dir "ollama_data/$dir"
}
