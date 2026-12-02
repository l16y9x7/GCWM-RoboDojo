#!/bin/bash
# SlimRoboHarness policy environment: same stack as robodojo (XPolicyLab server + robodojo package + SAM3).
# Run inside the policy conda/env from this directory:
#   bash install.sh [<robodojo checkout>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="${ROBODOJO_XPL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
if [[ ! -f "${XPL_ROOT}/setup_policy_server.py" ]]; then
    XPL_ROOT="$(cd "${SCRIPT_DIR}/../../../../robodojo_env/XPolicyLab" && pwd)"
fi
CHECKOUT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)"
if [[ -f "${CHECKOUT}/src/robodojo/__init__.py" ]]; then
    DEFAULT_SOURCE="${CHECKOUT}"
elif [[ -f "${XPL_ROOT}/../../src/robodojo/__init__.py" ]]; then
    DEFAULT_SOURCE="$(cd "${XPL_ROOT}/../.." && pwd)"
else
    DEFAULT_SOURCE=""
fi
ROBODOJO_SOURCE="${1:-${ROBODOJO_SOURCE:-${DEFAULT_SOURCE}}}"
if [[ -z "${ROBODOJO_SOURCE}" ]]; then
    echo "[install] robodojo checkout not found. Pass it: bash install.sh /path/to/robodojo" >&2
    exit 1
fi
SAM3_SOURCE="${SAM3_SOURCE:-git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8}"

if ! python -c "import torch, torchvision, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[install] this environment needs a CUDA build of torch, and the torchvision built for it," >&2
    exit 1
fi

constraints="$(mktemp)"
trap 'rm -f "${constraints}"' EXIT
python - > "${constraints}" <<'PY'
import importlib.metadata as md

for name in ("torch", "torchvision"):
    print(f"{name}=={md.version(name)}")
print("numpy>=1.26,<2")
print("opencv-python-headless<4.12")
PY
pip_install() { python -m pip install -c "${constraints}" "$@"; }

pip_install -e "${XPL_ROOT}"
if [[ -d "${ROBODOJO_SOURCE}" ]]; then
    pip_install -e "${ROBODOJO_SOURCE}"
else
    pip_install "robodojo @ ${ROBODOJO_SOURCE}"
fi
pip_install "numpy" "pillow" "pyyaml>=6" "httpx>=0.27" "mcp>=1.8,<2" "uvicorn"
pip_install "sam3 @ ${SAM3_SOURCE}" "einops" "pycocotools" "psutil"

python - <<'PY'
import torch
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
from sam3.model_builder import build_sam3_image_model  # noqa: F401

import robodojo.robots

robodojo.robots.get_adapter("robodojo_xpl_rgb").host_module()
print(f"[install] torch {torch.__version__}, SAM3 and robodojo import (SlimRoboHarness)")
PY

echo "[install] done.  SAM3 checkpoint: bash ${SCRIPT_DIR}/download_assets.sh"
echo "[install] SlimRoboHarness also needs the shared SAM3 service (ROBODOJO_SAM3_API_URL) at eval time."
