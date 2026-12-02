#!/bin/bash
# Optional local SAM3 checkpoint (shared SAM3 API is preferred at eval time).
#
#   bash download_assets.sh
#   bash download_assets.sh modelscope
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${SCRIPT_DIR}/checkpoints"
mkdir -p "${TARGET}"

if [[ "${1:-huggingface}" == "modelscope" ]]; then
    python -m pip install -q modelscope
    modelscope download --model facebook/sam3 sam3.pt --local_dir "${TARGET}"
else
    python -m pip install -q "huggingface_hub>=0.34"
    hf download facebook/sam3 sam3.pt --local-dir "${TARGET}"
fi

test -s "${TARGET}/sam3.pt"
echo "[assets] ${TARGET}/sam3.pt"
