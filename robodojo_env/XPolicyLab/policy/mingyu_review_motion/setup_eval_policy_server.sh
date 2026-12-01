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
XPL_ROOT="${ROBODOJO_XPL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
if [[ ! -f "${XPL_ROOT}/setup_policy_server.py" ]]; then
    XPL_ROOT="$(cd "${SCRIPT_DIR}/../../../../robodojo_env/XPolicyLab" && pwd)"
fi
if [[ ! -f "${XPL_ROOT}/setup_policy_server.py" ]]; then
    echo "[SERVER] cannot locate XPolicyLab runtime; set ROBODOJO_XPL_ROOT" >&2
    exit 1
fi
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

# Reuse the local PyRUA-Lean gateway settings without copying credentials.
ROBODOJO_ENV_FILE="${ROBODOJO_ENV_FILE:-${SCRIPT_DIR}/.env}"
if [[ -f "${ROBODOJO_ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${ROBODOJO_ENV_FILE}"
    set +a
fi
# The console owns the shared model credentials. Load that same config when
# policy instances are started independently of the console launcher.
REPOSITORY_ROOT="$(cd "${XPL_ROOT}/../.." && pwd)"
MODEL_API_ENV_FILE="${ROBODOJOGO_MODEL_API_ENV_FILE:-${REPOSITORY_ROOT}/console/policy_xpolicylab/model_api/.env}"
if [[ -f "${MODEL_API_ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${MODEL_API_ENV_FILE}"
    set +a
fi
unset HIGHWAY_TOKEN

export ROBODOJO_MODEL="${ROBODOJO_MODEL:-${ROBODOJOGO_MODEL_API_MODEL:-${DMXAPI_MODEL:-${PYRUALEAN_MODEL:-}}}}"
export ROBODOJO_BASE_URL="${ROBODOJO_BASE_URL:-${ROBODOJOGO_MODEL_API_BASE_URL:-${DMXAPI_BASE_URL:-${OPENAI_BASE_URL:-}}}}"
if [[ -z "${ROBODOJO_API_KEY_ENV:-}" ]]; then
    if [[ -n "${ROBODOJOGO_MODEL_API_KEY:-}" ]]; then
        export ROBODOJO_API_KEY_ENV=ROBODOJOGO_MODEL_API_KEY
    elif [[ -n "${DMXAPI_TOKEN:-}" ]]; then
        export ROBODOJO_API_KEY_ENV=DMXAPI_TOKEN
    elif [[ -n "${OPENAI_API_KEY:-}" ]]; then
        export ROBODOJO_API_KEY_ENV=OPENAI_API_KEY
    fi
fi

if [[ -z "${ROBODOJO_MODEL}" || -z "${ROBODOJO_BASE_URL}" || -z "${ROBODOJO_API_KEY_ENV:-}" || -z "${!ROBODOJO_API_KEY_ENV:-}" ]]; then
    echo "[SERVER] missing model settings; configure ${MODEL_API_ENV_FILE} or ${ROBODOJO_ENV_FILE}" >&2
    exit 1
fi

ROBODOJO_SOURCE="${ROBODOJO_SOURCE:-${SCRIPT_DIR}}"
if [[ ! -r "${ROBODOJO_SOURCE}/src/robodojo/features.py" ]]; then
    echo "[SERVER] cannot locate the review-motion source. Set ROBODOJO_SOURCE." >&2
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

# BENCH_ROOT on the path: `XPolicyLab.policy.robodojo` resolves whether or not XPolicyLab
# was pip-installed into this environment.
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${ROBODOJO_SOURCE}/src:${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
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
