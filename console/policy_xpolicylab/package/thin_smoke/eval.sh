#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
exec bash "${ROOT_DIR}/scripts/internal/run_policy_eval.sh" "${SCRIPT_DIR}" "$@"
