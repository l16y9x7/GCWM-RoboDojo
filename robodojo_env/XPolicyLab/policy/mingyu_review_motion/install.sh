#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="${ROBODOJO_XPL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
SOURCE="${1:-${ROBODOJO_SOURCE:-${SCRIPT_DIR}}}"
test -r "${SOURCE}/src/robodojo/features.py"
test -r "${XPL_ROOT}/model_template.py"
PYTHONPATH="${SOURCE}/src:${XPL_ROOT}/..:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  PYTHONDONTWRITEBYTECODE=1 EVAL_ENV_TYPE=debug python -B - <<'PY'
from XPolicyLab.policy.mingyu_review_motion.model import Model
from XPolicyLab.policy.mingyu_review_motion.deploy import eval_one_episode
assert callable(eval_one_episode)
Model({"action_type": "joint", "env_cfg_type": "arx_x5"})
print("Mingyu ARX X5 policy imported from the selected RoboDojo source")
PY
