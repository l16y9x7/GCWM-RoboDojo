#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
OPS="$PROJECT_ROOT/var/ops"
PID_FILE="$OPS/sam3.pid"
LOG_FILE="$OPS/sam3.log"

if [[ -f "$SCRIPT_DIR/sam3.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/sam3.env"
  set +a
fi

SAM3_PYTHON="${SAM3_PYTHON:-/home/skylar/miniconda3/envs/pyrualean/bin/python}"
SAM3_GPU_ID="${SAM3_GPU_ID:-0}"
SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-$SCRIPT_DIR/checkpoints/sam3.pt}"
ROBODOJO_SAM3_API_HOST="${ROBODOJO_SAM3_API_HOST:-127.0.0.1}"
ROBODOJO_SAM3_API_PORT="${ROBODOJO_SAM3_API_PORT:-25552}"
ROBODOJO_SAM3_API_URL="${ROBODOJO_SAM3_API_URL:-http://$ROBODOJO_SAM3_API_HOST:$ROBODOJO_SAM3_API_PORT}"
ROBODOJO_SAM3_API_TIMEOUT_S="${ROBODOJO_SAM3_API_TIMEOUT_S:-180}"
ROBODOJO_SAM3_BACKEND_ROOT="${ROBODOJO_SAM3_BACKEND_ROOT:-$(cd -- "$PROJECT_ROOT/../../GCWM-RoboDojo" && pwd)}"

ready() {
  curl -fsS --max-time 2 "$ROBODOJO_SAM3_API_URL/health" 2>/dev/null |
    python3 -c 'import json,sys; raise SystemExit(0 if json.load(sys.stdin).get("ready") is True else 1)' \
      >/dev/null 2>&1
}

matches() {
  [[ -r "/proc/$1/cmdline" ]] && tr '\0' ' ' <"/proc/$1/cmdline" | grep -Fq -- "-m policy_xpolicylab.model_api.server"
}

start_service() {
  mkdir -p "$OPS"
  if [[ -s "$PID_FILE" ]] && kill -0 "$(<"$PID_FILE")" 2>/dev/null && matches "$(<"$PID_FILE")"; then
    echo "SAM3 service already running (PID $(<"$PID_FILE"))"
    return
  fi
  rm -f "$PID_FILE"
  if ready; then
    echo "SAM3 service already reachable at $ROBODOJO_SAM3_API_URL (not started by this script)"
    return
  fi
  [[ -x "$SAM3_PYTHON" ]] || { echo "SAM3 Python is not executable: $SAM3_PYTHON" >&2; return 1; }
  [[ -f "$SAM3_CHECKPOINT_PATH" ]] || { echo "SAM3 checkpoint is missing: $SAM3_CHECKPOINT_PATH" >&2; return 1; }
  [[ -f "$ROBODOJO_SAM3_BACKEND_ROOT/src/robodojo/hosts/sam3_local.py" ]] || {
    echo "RoboDojo SAM3 backend is missing under $ROBODOJO_SAM3_BACKEND_ROOT" >&2
    return 1
  }

  setsid nohup env \
    CUDA_VISIBLE_DEVICES="$SAM3_GPU_ID" \
    SAM3_CHECKPOINT_PATH="$SAM3_CHECKPOINT_PATH" \
    ROBODOJO_SAM3_API_HOST="$ROBODOJO_SAM3_API_HOST" \
    ROBODOJO_SAM3_API_PORT="$ROBODOJO_SAM3_API_PORT" \
    ROBODOJO_SAM3_API_TIMEOUT_S="$ROBODOJO_SAM3_API_TIMEOUT_S" \
    PYTHONPATH="$PROJECT_ROOT:$ROBODOJO_SAM3_BACKEND_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$SAM3_PYTHON" -u -m policy_xpolicylab.model_api.server >>"$LOG_FILE" 2>&1 </dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$PID_FILE"
  local timeout_s="${SAM3_START_TIMEOUT_S:-240}"
  for ((i = 0; i < timeout_s; i++)); do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_FILE"
      echo "SAM3 service failed; see $LOG_FILE" >&2
      return 1
    fi
    if ready; then
      echo "SAM3 service ready at $ROBODOJO_SAM3_API_URL (PID $pid)"
      return
    fi
    sleep 1
  done
  echo "SAM3 service startup timed out; see $LOG_FILE" >&2
  return 1
}

stop_service() {
  [[ -s "$PID_FILE" ]] || { echo "SAM3 service not managed here"; return; }
  local pid
  pid="$(<"$PID_FILE")"
  if ! kill -0 "$pid" 2>/dev/null || ! matches "$pid"; then
    rm -f "$PID_FILE"
    echo "SAM3 service PID file was stale"
    return
  fi
  kill -TERM "$pid"
  for _ in {1..30}; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_FILE"
      echo "SAM3 service stopped"
      return
    fi
    sleep 1
  done
  echo "SAM3 service did not stop; PID $pid retained" >&2
  return 1
}

case "${1:-}" in
  start) start_service ;;
  stop) stop_service ;;
  restart) stop_service; start_service ;;
  status)
    ready && echo "SAM3 service: up at $ROBODOJO_SAM3_API_URL" || echo "SAM3 service: down"
    ;;
  *) echo "Usage: $0 {start|stop|restart|status}" >&2; exit 2 ;;
esac
