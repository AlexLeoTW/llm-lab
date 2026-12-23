#!/usr/bin/env bash
# Muse Glimmer 1.5 UD-IQ4_XS from Unsloth, quantized from the BF16 weights, with Unsloth's DFlash-2 drafter.
# Text only: the vision projector is left out because no suite sends images.
# Downloads both files at a pinned revision into ollama_data/imports/muse-glimmer-1.5/3fd47b689ebdc2e160b537717cae869a85e1811a/UD-IQ4_XS.
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../../../../scripts/lib.sh"

already_installed muse-glimmer-1.5:ud-iq4-xs && exit 0

hf_download unsloth/Muse-Glimmer-1.5-30B-GGUF 3fd47b689ebdc2e160b537717cae869a85e1811a \
    Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf imports/muse-glimmer-1.5/3fd47b689ebdc2e160b537717cae869a85e1811a/UD-IQ4_XS
hf_download unsloth/Muse-Glimmer-1.5-30B-GGUF 3fd47b689ebdc2e160b537717cae869a85e1811a \
    dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf imports/muse-glimmer-1.5/3fd47b689ebdc2e160b537717cae869a85e1811a/UD-IQ4_XS
create muse-glimmer-1.5:ud-iq4-xs "$here/Modelfile"
