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

SAM3_PYTHON="${SAM3_PYTHON:-${ROBODOJO_POLICY_PYTHON:-$(command -v python3)}}"
SAM3_GPU_ID="${SAM3_GPU_ID:-0}"
SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-$SCRIPT_DIR/checkpoints/sam3.pt}"
ROBODOJO_SAM3_API_HOST="${ROBODOJO_SAM3_API_HOST:-127.0.0.1}"
ROBODOJO_SAM3_API_PORT="${ROBODOJO_SAM3_API_PORT:-25552}"
ROBODOJO_SAM3_API_URL="${ROBODOJO_SAM3_API_URL:-http://$ROBODOJO_SAM3_API_HOST:$ROBODOJO_SAM3_API_PORT}"
ROBODOJO_SAM3_API_TIMEOUT_S="${ROBODOJO_SAM3_API_TIMEOUT_S:-180}"
ROBODOJO_SAM3_BACKEND_ROOT="${ROBODOJO_SAM3_BACKEND_ROOT:-$(cd -- "$PROJECT_ROOT/.." && pwd)}"

ready() {
  curl -fsS --max-time 2 "$ROBODOJO_SAM3_API_URL/health" 2>/dev/null |
    python3 -c 'import json,sys; raise SystemExit(0 if json.load(sys.stdin).get("ready") is True else 1)' \
      >/dev/null 2>&1
}

matches() {
  [[ -r "/proc/$1/cmdline" ]] && tr '\0' ' ' <"/proc/$1/cmdline" | grep -Fq -- "-m policy_xpolicylab.model_api.server"
}

# 0: live and signalable, 3: absent, 1: unsafe/permission denied.
# kill -0 in shell cannot distinguish ESRCH from EPERM reliably.
pid_state() {
  python3 - "$1" "$2" <<'PY'
import os, sys
name, value = sys.argv[1:]
if not value.isdecimal() or int(value) <= 1:
    print(f"{name}: invalid PID {value!r}; PID file retained", file=sys.stderr)
    sys.exit(1)
try:
    os.kill(int(value), 0)
except ProcessLookupError:
    sys.exit(3)
except PermissionError:
    print(f"{name}: no permission to control PID {value}; PID file retained", file=sys.stderr)
    sys.exit(1)
except (OSError, OverflowError) as exc:
    print(f"{name}: cannot inspect PID {value} ({type(exc).__name__}); PID file retained", file=sys.stderr)
    sys.exit(1)
PY
}

check_pid_file() {
  [[ -e "$PID_FILE" ]] || return 3
  [[ -r "$PID_FILE" ]] || { echo "SAM3: cannot read $PID_FILE; PID file retained" >&2; return 1; }
  [[ -s "$PID_FILE" ]] || return 3
  local pid rc
  pid="$(<"$PID_FILE")"
  if pid_state SAM3 "$pid"; then :; else
    return $?
  fi
  [[ -r "/proc/$pid/cmdline" ]] || {
    echo "SAM3: cannot inspect command for PID $pid; PID file retained" >&2; return 1;
  }
  matches "$pid" || { echo "SAM3: PID $pid does not match this service; PID file retained" >&2; return 1; }
}

check_stop() {
  local rc
  if check_pid_file; then return; else rc=$?; fi
  [[ "$rc" == 3 ]] || return "$rc"
}

check_restart() {
  check_start
  local rc
  if check_pid_file; then return; else rc=$?; fi
  [[ "$rc" == 3 ]] || return "$rc"
  if curl -sS --max-time 2 -o /dev/null "$ROBODOJO_SAM3_API_URL/health" >/dev/null 2>&1; then
    echo "SAM3: service endpoint is reachable but no live managed PID is recorded in $PID_FILE; restart refused (no services stopped)" >&2
    return 1
  fi
}

check_start() {
  [[ -x "$SAM3_PYTHON" ]] || { echo "SAM3 Python is not executable: $SAM3_PYTHON" >&2; return 1; }
  [[ -f "$SAM3_CHECKPOINT_PATH" ]] || { echo "SAM3 checkpoint is missing: $SAM3_CHECKPOINT_PATH" >&2; return 1; }
  [[ -f "$ROBODOJO_SAM3_BACKEND_ROOT/src/robodojo/hosts/sam3_local.py" ]] || {
    echo "RoboDojo SAM3 backend is missing under $ROBODOJO_SAM3_BACKEND_ROOT" >&2
    return 1
  }
}

start_service() {
  check_stop
  mkdir -p "$OPS"
  if [[ -s "$PID_FILE" ]]; then
    if pid_state SAM3 "$(<"$PID_FILE")"; then
      echo "SAM3 service already running (PID $(<"$PID_FILE"))"
      return
    else
      local rc=$?; [[ "$rc" == 3 ]] || return "$rc"
    fi
  fi
  rm -f "$PID_FILE"
  if ready; then
    echo "SAM3 service already reachable at $ROBODOJO_SAM3_API_URL (not started by this script)"
    return
  fi
  check_start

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
    if pid_state SAM3 "$pid"; then :; else
      local rc=$?
      [[ "$rc" == 3 ]] && rm -f "$PID_FILE"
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
  check_stop
  [[ -s "$PID_FILE" ]] || { echo "SAM3 service not managed here"; return; }
  local pid rc
  pid="$(<"$PID_FILE")"
  if pid_state SAM3 "$pid"; then :; else
    rc=$?; [[ "$rc" == 3 ]] || return "$rc"
    rm -f "$PID_FILE"; echo "SAM3 service PID file was stale"; return
  fi
  if ! kill -TERM "$pid"; then
    echo "SAM3: cannot stop PID $pid; PID file retained" >&2; return 1
  fi
  for _ in {1..30}; do
    if pid_state SAM3 "$pid"; then :; else
      rc=$?; [[ "$rc" == 3 ]] || return "$rc"
      rm -f "$PID_FILE"; echo "SAM3 service stopped"; return
    fi
    sleep 1
  done
  echo "SAM3 service did not stop; PID $pid retained" >&2
  return 1
}

case "${1:-}" in
  start) start_service ;;
  stop) stop_service ;;
  restart) check_restart; stop_service; start_service ;;
  check-restart) check_restart ;;
  check-start) check_start ;;
  check-stop) check_stop ;;
  status)
    ready && echo "SAM3 service: up at $ROBODOJO_SAM3_API_URL" || echo "SAM3 service: down"
    ;;
  *) echo "Usage: $0 {start|stop|restart|status|check-start|check-stop|check-restart}" >&2; exit 2 ;;
esac
