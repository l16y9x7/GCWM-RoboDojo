#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f "$SCRIPT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.env"
  set +a
fi
MODEL_API_ENV="$SCRIPT_DIR/model_api/.env"
if [[ -f "$MODEL_API_ENV" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$MODEL_API_ENV"
  set +a
fi
SAM3_ENV="$SCRIPT_DIR/model_api/sam3.env"
if [[ -f "$SAM3_ENV" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$SAM3_ENV"
  set +a
fi
export ROBODOJOGO_MODEL_API_BASE_URL="${ROBODOJOGO_MODEL_API_BASE_URL:-${DMXAPI_BASE_URL:-${OPENAI_BASE_URL:-}}}"
export ROBODOJOGO_MODEL_API_KEY="${ROBODOJOGO_MODEL_API_KEY:-${DMXAPI_TOKEN:-${OPENAI_API_KEY:-}}}"
export ROBODOJOGO_MODEL_API_MODEL="${ROBODOJOGO_MODEL_API_MODEL:-${DMXAPI_MODEL:-${PYRUALEAN_MODEL:-}}}"
export ROBODOJO_SAM3_API_URL="${ROBODOJO_SAM3_API_URL:-http://127.0.0.1:25552}"
export ROBODOJO_SAM3_API_TIMEOUT_S="${ROBODOJO_SAM3_API_TIMEOUT_S:-180}"
curl -fsS --max-time 3 "$ROBODOJO_SAM3_API_URL/health" >/dev/null || {
  echo "Shared SAM3 service is unavailable at $ROBODOJO_SAM3_API_URL; start model_api first" >&2
  exit 1
}
unset HIGHWAY_TOKEN OPENAI_API_KEY DMXAPI_BASE_URL DMXAPI_TOKEN DMXAPI_MODEL PYRUALEAN_MODEL
REPO_ROOT="$(cd -- "$PROJECT_DIR/.." && pwd)"
export PYTHONPATH="$PROJECT_DIR:$REPO_ROOT/src:$REPO_ROOT/robodojo_env:$REPO_ROOT/robodojo_env/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_DIR"
exec "${ROBODOJO_POLICY_PYTHON:-python3}" -m policy_xpolicylab.src.server "$@"
