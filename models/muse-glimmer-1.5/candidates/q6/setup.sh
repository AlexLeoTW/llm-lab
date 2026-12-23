#!/usr/bin/env bash
# Muse Glimmer 1.5 UD-Q6_K_XL from Unsloth, quantized from the BF16 weights, with Unsloth's DFlash-2 drafter.
# Text only: the vision projector is left out because no suite sends images.
# Downloads both files at a pinned revision into ollama_data/imports/muse-glimmer-1.5/3fd47b689ebdc2e160b537717cae869a85e1811a/UD-Q6_K_XL.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed muse-glimmer-1.5:ud-q6-k-xl && exit 0

hf_download unsloth/Muse-Glimmer-1.5-30B-GGUF 3fd47b689ebdc2e160b537717cae869a85e1811a \
    Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf imports/muse-glimmer-1.5/3fd47b689ebdc2e160b537717cae869a85e1811a/UD-Q6_K_XL
hf_download unsloth/Muse-Glimmer-1.5-30B-GGUF 3fd47b689ebdc2e160b537717cae869a85e1811a \
    dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf imports/muse-glimmer-1.5/3fd47b689ebdc2e160b537717cae869a85e1811a/UD-Q6_K_XL
create muse-glimmer-1.5:ud-q6-k-xl "$here/Modelfile"
