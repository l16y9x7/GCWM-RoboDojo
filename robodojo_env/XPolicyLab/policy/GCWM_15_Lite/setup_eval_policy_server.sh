#!/bin/bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${GCWM_ENV_FILE:-}" && -f "$here/.env" ]]; then
    export GCWM_ENV_FILE="$here/.env"
fi

# Share GCWM_15's runtime, credential loading and gateway configuration.
exec bash "$here/../GCWM_15/setup_eval_policy_server.sh" "${@:1:9}" "${10:-localhost}" "$here"
