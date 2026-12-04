#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="${ROBODOJO_XPL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
SOURCE="${SCRIPT_DIR}"
test -r "${SOURCE}/src/robodojo/hosts/robodojo_sight.py"
test -r "${XPL_ROOT}/model_template.py"
PYTHONPATH="${SOURCE}/src:${XPL_ROOT}/..:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  PYTHONDONTWRITEBYTECODE=1 EVAL_ENV_TYPE=debug python -B - <<'PY'
from XPolicyLab.policy.eugene_action_verify_261204.model import Model
from XPolicyLab.policy.eugene_action_verify_261204.deploy import eval_one_episode
assert callable(eval_one_episode)
Model({"action_type": "joint", "env_cfg_type": "arx_x5"})
print("eugene_action_verify_261204 ARX X5 policy imported from the selected RoboDojo source")
PY
