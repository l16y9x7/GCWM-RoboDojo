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

# The package vendored next to this script.  GCWM_SOURCE names another checkout.
GCWM_ROOT="${GCWM_SOURCE:-${SCRIPT_DIR}/GCWM}"
if [[ ! -f "${GCWM_ROOT}/src/GCWM/__init__.py" ]]; then
    echo "[SERVER] GCWM package not found at ${GCWM_ROOT}" >&2
    exit 1
fi
GCWM_ROOT="$(cd "${GCWM_ROOT}" && pwd)"

# The model's endpoint and name: from the environment, or from an env file next to this script
# (GCWM_ENV_FILE) that keeps credentials out of the repository.
GCWM_ENV_FILE="${GCWM_ENV_FILE:-${SCRIPT_DIR}/.env}"
if [[ -f "${GCWM_ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${GCWM_ENV_FILE}"
    set +a
fi

# Older launches used the ROBODOJO_ prefix. Fill GCWM_ from those only when unset.
while IFS='=' read -r old_name _; do
    [[ "${old_name}" == ROBODOJO_* ]] || continue
    new_name="GCWM_${old_name#ROBODOJO_}"
    if [[ -z "${!new_name:-}" && -n "${!old_name:-}" ]]; then
        export "${new_name}=${!old_name}"
    fi
done < <(compgen -e)

export GCWM_MODEL="${GCWM_MODEL:-}"
export GCWM_BASE_URL="${GCWM_BASE_URL:-${OPENAI_BASE_URL:-}}"
if [[ -z "${GCWM_API_KEY_ENV:-}" && -n "${OPENAI_API_KEY:-}" ]]; then
    export GCWM_API_KEY_ENV=OPENAI_API_KEY
fi

if [[ -z "${GCWM_MODEL}" || -z "${GCWM_BASE_URL}" ]]; then
    echo "[SERVER] missing model settings; set GCWM_MODEL/GCWM_BASE_URL or provide ${GCWM_ENV_FILE}" >&2
    exit 1
fi

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${policy_conda_env}"

# SAM3's checkpoint: where download_assets.sh puts it, unless the caller names another.
if [[ -z "${SAM3_CHECKPOINT_PATH:-}" && -f "${SCRIPT_DIR}/checkpoints/sam3.pt" ]]; then
    export SAM3_CHECKPOINT_PATH="${SCRIPT_DIR}/checkpoints/sam3.pt"
fi

# Vendored src first, so this copy is imported ahead of any other GCWM install.
# BENCH_ROOT on the path: `XPolicyLab.policy.GCWM` resolves whether or not XPolicyLab
# was pip-installed into this environment.
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${GCWM_ROOT}/src:${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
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
