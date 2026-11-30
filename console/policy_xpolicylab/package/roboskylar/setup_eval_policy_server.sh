#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_conda_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

# The policy-access service provides the shared RoboDojoGo model API settings.
export ROBOSKYLAR_MODEL="${ROBOSKYLAR_MODEL:-${ROBODOJOGO_MODEL_API_MODEL:-}}"
export ROBOSKYLAR_BASE_URL="${ROBOSKYLAR_BASE_URL:-${ROBODOJOGO_MODEL_API_BASE_URL:-}}"
export ROBOSKYLAR_API_KEY_ENV=ROBODOJOGO_MODEL_API_KEY

if [[ -z "${ROBOSKYLAR_MODEL}" || -z "${ROBOSKYLAR_BASE_URL}" ]]; then
    echo "[SERVER] missing model settings; configure the shared RoboDojoGo model API in policy_xpolicylab/model_api/.env" >&2
    exit 1
fi
if [[ -z "${ROBODOJOGO_MODEL_API_KEY:-}" ]]; then
    echo "[SERVER] missing API key; configure the shared RoboDojoGo model API in policy_xpolicylab/model_api/.env" >&2
    exit 1
fi

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${policy_conda_env}"

if [[ -z "${ROBODOJO_SAM3_API_URL:-}" ]]; then
    echo "[SERVER] shared SAM3 service is required; start RoboDojoGo model_api first" >&2
    exit 1
fi
unset SAM3_CHECKPOINT_PATH

# BENCH_ROOT on the path: `XPolicyLab.policy.roboskylar` resolves whether or not XPolicyLab
# was pip-installed into this environment.
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    python "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}"
