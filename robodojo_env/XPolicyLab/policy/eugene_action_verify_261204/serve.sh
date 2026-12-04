#!/usr/bin/env bash
set -euo pipefail

package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="${ROBODOJO_XPL_ROOT:-/data4/robodojo/GCWM-RoboDojo/robodojo_env/XPolicyLab}"
python=/home/skylar/miniconda3/envs/pyrualean/bin/python

export ROBODOJO_MODEL="${ROBODOJOGO_MODEL_API_MODEL:?platform model is missing}"
export ROBODOJO_BASE_URL="${ROBODOJOGO_MODEL_API_BASE_URL:?platform model endpoint is missing}"
: "${ROBODOJOGO_MODEL_API_KEY:?platform model credential is missing}"
export ROBODOJO_API_KEY_ENV=ROBODOJOGO_MODEL_API_KEY
export ROBODOJO_SAM3_API_URL="${ROBODOJO_SAM3_API_URL:-http://127.0.0.1:25552}"
export ROBODOJO_RESULT_DIR="${ROBODOJO_RESULT_DIR:-${AGENT_RESULTS_ROOT:-/data4/robodojo/GCWM-RoboDojo/console/results}}"
source_root="$package_dir"
export PYTHONPATH="$source_root/src:$xpl_root/..:$xpl_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

exec "$python" -B -u "$xpl_root/setup_policy_server.py" \
    --config-path "$package_dir/deploy.yml" --host 127.0.0.1 --port "${1:?missing policy port}" \
    --overrides bench_name=RoboDojo env_cfg_type=arx_x5 ckpt_name=no-checkpoint
