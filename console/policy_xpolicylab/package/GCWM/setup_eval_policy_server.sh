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

# Reuse the repository-wide model gateway configuration when the policy is
# launched by the console. Keep credentials in the private model_api env file;
# they do not need to be copied into each policy package.
REPOSITORY_ROOT="$(cd "${XPL_ROOT}/../.." && pwd)"
MODEL_API_ENV_FILE="${ROBODOJOGO_MODEL_API_ENV_FILE:-${REPOSITORY_ROOT}/console/policy_xpolicylab/model_api/.env}"
if [[ -f "${MODEL_API_ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${MODEL_API_ENV_FILE}"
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
export GCWM_MODEL="${GCWM_MODEL:-${ROBODOJOGO_MODEL_API_MODEL:-}}"
export GCWM_BASE_URL="${GCWM_BASE_URL:-${ROBODOJOGO_MODEL_API_BASE_URL:-${OPENAI_BASE_URL:-}}}"
if [[ -z "${OPENAI_API_KEY:-}" && -n "${ROBODOJOGO_MODEL_API_KEY:-}" ]]; then
    export OPENAI_API_KEY="${ROBODOJOGO_MODEL_API_KEY}"
fi
if [[ -z "${GCWM_API_KEY_ENV:-}" && -n "${OPENAI_API_KEY:-}" ]]; then
    export GCWM_API_KEY_ENV=OPENAI_API_KEY
fi

if [[ -z "${GCWM_MODEL}" || -z "${GCWM_BASE_URL}" ]]; then
    echo "[SERVER] missing model settings; set GCWM_MODEL/GCWM_BASE_URL or provide ${GCWM_ENV_FILE}" >&2
    exit 1
fi

# All policy instances use the shared SAM3 service. Do not fall back to a
# per-instance checkpoint, which would duplicate the model on the GPU.
export GCWM_SAM3_API_URL="${GCWM_SAM3_API_URL:-${ROBODOJO_SAM3_API_URL:-http://127.0.0.1:25552}}"
export GCWM_SAM3_API_TIMEOUT_S="${GCWM_SAM3_API_TIMEOUT_S:-180}"
if ! curl -fsS --max-time 3 "${GCWM_SAM3_API_URL}/health" >/dev/null; then
    echo "[SERVER] shared SAM3 service is unavailable at ${GCWM_SAM3_API_URL}" >&2
    exit 1
fi

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${policy_conda_env}"

# The shared SAM3 endpoint is mandatory; never load a local checkpoint here.
unset SAM3_CHECKPOINT_PATH

# Vendored src first, so this copy is imported ahead of any other GCWM install.
# BENCH_ROOT on the path: `XPolicyLab.policy.GCWM` resolves whether or not XPolicyLab
# was pip-installed into this environment.
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${GCWM_ROOT}/src:${REPOSITORY_ROOT}/src:${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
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
