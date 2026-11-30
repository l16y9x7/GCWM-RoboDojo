#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_SCRIPT="$ROOT_DIR/sim_execution/start.sh"
ENV_FILE="${SIM_EXEC_ENV_FILE:-$ROOT_DIR/sim_execution/.env}"

usage() {
  cat <<'EOF'
Usage: ./start.sh {start|stop|restart|status|check|containers|logs}
       ./start.sh {start-container|stop-container|restart-container} CONTAINER_NAME

  start / stop / restart  Start, stop, or restart the runtime and all managed GPU containers
  status                  Show runtime and managed container status
  containers              List the managed container names and GPU indices
  *-container NAME        Control one configured managed container by its exact name
  check                   Validate runtime configuration and image
  logs                    Follow the runtime manager log
EOF
}

load_config() {
  [[ -f "$ENV_FILE" ]] || { echo "Missing config: $ENV_FILE" >&2; return 1; }
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
}

container_gpu() {
  local wanted="$1" gpu prefix
  prefix="${SIM_EXEC_CONTAINER_PREFIX:-robodojo-go-sim}"
  IFS=',' read -r -a configured_gpus <<<"${SIM_EXEC_GPU_INDICES:-3}"
  for gpu in "${configured_gpus[@]}"; do
    gpu="${gpu//[[:space:]]/}"
    if [[ "$wanted" == "${prefix}-gpu-${gpu}" ]]; then
      printf '%s\n' "$gpu"
      return 0
    fi
  done
  echo "Unknown managed container '$wanted'. Run './start.sh containers' to list valid names." >&2
  return 1
}

[[ -x "$RUNTIME_SCRIPT" ]] || { echo "Missing runtime manager: $RUNTIME_SCRIPT" >&2; exit 1; }

case "${1:-}" in
  start|stop|restart|status|check|containers|logs)
    load_config
    exec "$RUNTIME_SCRIPT" "$1"
    ;;
  start-container|stop-container|restart-container)
    [[ $# -eq 2 ]] || { usage >&2; exit 2; }
    load_config
    gpu="$(container_gpu "$2")"
    exec "$RUNTIME_SCRIPT" "$1" "$gpu"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
