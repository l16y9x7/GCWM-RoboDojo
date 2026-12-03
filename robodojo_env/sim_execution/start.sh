#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${SIM_EXEC_ENV_FILE:-${ROOT_DIR}/sim_execution/.env}"
PID_FILE="${ROOT_DIR}/var/sim_execution.pid"
LOG_FILE="${ROOT_DIR}/var/sim_execution.log"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

export SIM_EXEC_STATE_PATH="${SIM_EXEC_STATE_PATH:-${ROOT_DIR}/var/sim_execution.sqlite3}"
export SIM_EXEC_LOG_PATH="${SIM_EXEC_LOG_PATH:-${LOG_FILE}}"

runtime() {
  python3 -m sim_execution.runtime "$@"
}

runtime_request() {
  local path="$1"
  local -a headers=()
  if [[ -n "${SIM_EXEC_TOKEN:-}" ]]; then
    headers+=(--header "Authorization: Bearer ${SIM_EXEC_TOKEN}")
  fi
  curl -fsS "${headers[@]}" \
    "http://${SIM_EXEC_HOST:-127.0.0.1}:${SIM_EXEC_PORT:-25600}${path}"
}

process_matches() {
  local pid="$1" expected="$2" cmdline
  [[ -r "/proc/${pid}/cmdline" ]] || return 1
  cmdline="$(tr '\0' ' ' <"/proc/${pid}/cmdline" 2>/dev/null)" || return 1
  [[ "${cmdline}" == *"${expected}"* ]]
}

is_running() {
  [[ -s "${PID_FILE}" ]] || return 1
  local pid
  pid="$(<"${PID_FILE}")"
  kill -0 "${pid}" 2>/dev/null || return 1
  process_matches "${pid}" "-m sim_execution.runtime serve" || return 1
  runtime_request "/healthz" >/dev/null 2>&1
}

stop_service() {
  if [[ -s "${PID_FILE}" ]]; then
    local pid
    pid="$(<"${PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null && process_matches "${pid}" "-m sim_execution.runtime serve"; then
      kill -TERM "${pid}" 2>/dev/null || true
      for _ in {1..30}; do
        kill -0 "${pid}" 2>/dev/null || break
        sleep 1
      done
    fi
    rm -f "${PID_FILE}"
  fi
}

usage() {
  cat <<'EOF'
Usage: ./sim_execution/start.sh {start|stop|restart|status|check|build|logs|containers}

  start      Start the runtime API and apply GPU container limits from the scheduler
  stop       Stop the runtime API and only the containers carrying this layer's label
  restart    Restart the runtime API and managed containers
  status     Show the runtime API and workstation snapshot
  check      Validate config, Docker, image, assets, and API port availability
  build      Build SIM_EXEC_IMAGE from this RoboDojo checkout
  logs       Follow the runtime manager log
  containers List configured managed containers
  start-container GPU_INDEX
  stop-container GPU_INDEX
  restart-container GPU_INDEX
EOF
}

mkdir -p "${ROOT_DIR}/var"
cd "${ROOT_DIR}"
if [[ -n "${SIM_EXEC_SYSTEMD_UNIT:-}" ]]; then
  case "${1:-}" in
    start) exec systemctl start "$SIM_EXEC_SYSTEMD_UNIT" ;;
    stop) systemctl stop "$SIM_EXEC_SYSTEMD_UNIT"; runtime stop; exit ;;
    restart)
      runtime check
      systemctl stop "$SIM_EXEC_SYSTEMD_UNIT"
      runtime remove-containers
      exec systemctl start "$SIM_EXEC_SYSTEMD_UNIT"
      ;;
  esac
fi
case "${1:-}" in
  start)
    if is_running; then
      echo "RoboDojo runtime already running"
      exit 0
    fi
    runtime check
    # Detach the runtime from the caller's process group.  On the node host a
    # plain nohup can still be reaped when the launcher session exits, leaving
    # the managed containers alive but port 25600 unavailable to sim_node.
    setsid nohup python3 -m sim_execution.runtime serve >>"${LOG_FILE}" 2>&1 &
    echo "$!" >"${PID_FILE}"
    for _ in {1..30}; do
      if is_running; then
        echo "RoboDojo runtime started at http://${SIM_EXEC_HOST:-127.0.0.1}:${SIM_EXEC_PORT:-25600}"
        exit 0
      fi
      sleep 1
    done
    echo "RoboDojo runtime failed to start; inspect ${LOG_FILE}" >&2
    exit 1
    ;;
  stop)
    stop_service
    runtime stop
    echo "RoboDojo runtime and managed containers stopped"
    ;;
  restart)
    stop_service
    runtime check
    runtime remove-containers
    setsid nohup python3 -m sim_execution.runtime serve >>"${LOG_FILE}" 2>&1 &
    echo "$!" >"${PID_FILE}"
    for _ in {1..30}; do
      if is_running; then
        echo "RoboDojo runtime restarted"
        exit 0
      fi
      sleep 1
    done
    echo "RoboDojo runtime failed to restart; inspect ${LOG_FILE}" >&2
    exit 1
    ;;
  status)
    if is_running; then
      runtime_request "/v1/runtime/status"
      echo
    else
      echo "RoboDojo runtime is stopped"
      runtime containers
      exit 1
    fi
    ;;
  check)
    runtime check
    if is_running; then
      echo "runtime API reachable"
    else
      echo "runtime API is not running (configuration and image checks passed)"
    fi
    ;;
  build)
    build_network_args=()
    case "${DOCKER_HOST:-}" in
      unix:///run/robodojo-docker/docker.sock|unix:///var/run/robodojo-docker/docker.sock)
        # The dedicated simulator daemon disables the default bridge.
        build_network_args=(--network=host)
        ;;
    esac
    docker build "${build_network_args[@]}" -t "${SIM_EXEC_IMAGE:-robodojo-go-sim:local}" "${ROOT_DIR}"
    ;;
  logs)
    touch "${LOG_FILE}"
    tail -n 100 -f "${LOG_FILE}"
    ;;
  containers)
    runtime containers
    ;;
  start-container|stop-container|restart-container)
    [[ $# -eq 2 ]] || { usage >&2; exit 2; }
    runtime "$1" "$2"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
