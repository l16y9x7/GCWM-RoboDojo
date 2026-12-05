#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
if [[ "${EVAL_ENV_TYPE:-}" == debug ]]; then
    export ROBODOJOGO_MODEL_API_MODEL=debug ROBODOJOGO_MODEL_API_BASE_URL=http://127.0.0.1 ROBODOJOGO_MODEL_API_KEY=debug
fi
exec bash "$dir/serve.sh" "${9:?missing port}"
