#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
export PYTHONPATH="$ROOT:$REPO_ROOT/src:$REPO_ROOT/robodojo_env:$REPO_ROOT/robodojo_env/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
OPS="$ROOT/var/ops"

load_config() {
  local file
  for file in "$ROOT/policy_xpolicylab/.env" "$ROOT/task_scheduler/.env"; do
    [[ -f "$file" ]] || { echo "Missing config: $file" >&2; return 1; }
    set -a
    # shellcheck disable=SC1090
    source "$file"
    set +a
  done
  export PYTHONUNBUFFERED=1
}

matches() {
  [[ -r "/proc/$1/cmdline" ]] && tr '\0' ' ' <"/proc/$1/cmdline" | grep -Fq -- "$2"
}

ready_policy() { bash -c "</dev/tcp/127.0.0.1/${POLICY_ACCESS_PORT:-25542}" >/dev/null 2>&1; }
ready_scheduler() {
  curl -fsS --max-time 2 -H "Authorization: Bearer ${SCHEDULER_TOKEN:-}" \
    "http://127.0.0.1:${SCHEDULER_PORT:-25560}/health" >/dev/null 2>&1
}
ready_web() {
  curl -sS --max-time 2 "http://127.0.0.1:${WEB_PORT:-25541}/api/health" 2>/dev/null |
    python3 -c 'import json,sys; raise SystemExit(0 if json.load(sys.stdin).get("status") in {"ok","degraded"} else 1)' >/dev/null 2>&1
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
  local name="$1" pidfile="$2" signature="$3" rc
  [[ -e "$pidfile" ]] || return 3
  [[ -r "$pidfile" ]] || { echo "$name: cannot read $pidfile; PID file retained" >&2; return 1; }
  [[ -s "$pidfile" ]] || return 3
  MANAGED_PID="$(<"$pidfile")"
  if pid_state "$name" "$MANAGED_PID"; then :; else return $?; fi
  [[ -r "/proc/$MANAGED_PID/cmdline" ]] || {
    echo "$name: cannot inspect command for PID $MANAGED_PID; PID file retained" >&2; return 1;
  }
  if matches "$MANAGED_PID" "$signature"; then return 0; fi
  if [[ "$name" == web ]] && matches "$MANAGED_PID" "http.server ${WEB_PORT:-25541}" && matches "$MANAGED_PID" "$ROOT/web"; then return 0; fi
  echo "$name: PID $MANAGED_PID does not match this service; PID file retained" >&2
  return 1
}

check_stop_one() {
  local rc
  if check_pid_file "$@"; then return; else rc=$?; fi
  [[ "$rc" == 3 ]] || return "$rc"
}

start_one() {
  local name="$1" entry="$2" pidfile="$3" logfile="$4" signature="$5" probe="$6" rc
  if check_pid_file "$name" "$pidfile" "$signature"; then
    echo "$name already running (PID $MANAGED_PID)"
    return
  else rc=$?; [[ "$rc" == 3 ]] || return "$rc"; fi
  rm -f "$pidfile"
  if "$probe"; then
    echo "$name already reachable (not started by this script)"
    return
  fi
  # Detach managed services from the caller's session.  A plain `nohup` is
  # insufficient on hosts where the launcher reaps its process group after
  # the command returns, which made Scheduler appear to start and then vanish.
  setsid nohup "$entry" >>"$logfile" 2>&1 </dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$pidfile"
  for _ in {1..20}; do
    if pid_state "$name" "$pid"; then :; else
      rc=$?; [[ "$rc" == 3 ]] && rm -f "$pidfile"
      echo "$name failed or cannot be inspected (PID $pid); see $logfile" >&2; return 1
    fi
    "$probe" && { echo "$name ready (PID $pid)"; return; }
    sleep 1
  done
  echo "$name startup timed out; see $logfile" >&2
  return 1
}

start_web() {
  local pidfile="$OPS/web.pid" logfile="$OPS/web.log" signature="-m web.server" rc
  if check_pid_file web "$pidfile" "$signature"; then
    if matches "$MANAGED_PID" "$signature"; then
      echo "web already running (PID $MANAGED_PID)"
      return
    fi
    # An old static web server is managed by the same owner; wait for its exit.
    stop_one web "$pidfile" "$signature"
  else rc=$?; [[ "$rc" == 3 ]] || return "$rc"; fi
  rm -f "$pidfile"
  if ready_web; then echo "web already reachable (not started by this script)"; return; fi
  (cd "$ROOT" && exec setsid nohup python3 -u -m web.server) >>"$logfile" 2>&1 </dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$pidfile"
  for _ in {1..10}; do
    if pid_state web "$pid"; then :; else
      rc=$?; [[ "$rc" == 3 ]] && rm -f "$pidfile"
      echo "web failed or cannot be inspected (PID $pid); see $logfile" >&2; return 1
    fi
    ready_web && { echo "web ready at http://127.0.0.1:${WEB_PORT:-25541}"; return; }
    sleep 1
  done
  echo "web startup timed out; see $logfile" >&2
  return 1
}

stop_one() {
  local name="$1" pidfile="$2" signature="$3" pid rc
  if check_pid_file "$name" "$pidfile" "$signature"; then pid="$MANAGED_PID"; else
    rc=$?; [[ "$rc" == 3 ]] || return "$rc"
    if [[ -e "$pidfile" ]]; then rm -f "$pidfile"; echo "$name PID file was stale"; else echo "$name not managed here"; fi
    return
  fi
  if ! kill -TERM "$pid"; then
    echo "$name: cannot stop PID $pid; PID file retained" >&2; return 1
  fi
  for _ in {1..15}; do
    if pid_state "$name" "$pid"; then :; else
      rc=$?; [[ "$rc" == 3 ]] || return "$rc"
      rm -f "$pidfile"; echo "$name stopped"; return
    fi
    sleep 1
  done
  echo "$name did not stop; PID $pid retained" >&2
  return 1
}

check_start() {
  load_config
  python3 "$REPO_ROOT/tools/prepare_workspace.py" --policy-only --check-only
  [[ -f "$ROOT/web/index.html" ]] || { echo "Missing $ROOT/web/index.html" >&2; return 1; }
  (cd "$ROOT" && python3 -B -c 'import task_scheduler.server; import web.server')
  (cd "$ROOT" && "${ROBODOJO_POLICY_PYTHON:-python3}" -B -c 'from client_server.ws.model_client import WsModelClient; import policy_xpolicylab.src.server') || {
    echo "policy-access: dependency check failed with ${ROBODOJO_POLICY_PYTHON:-python3}; no service was stopped" >&2
    return 1
  }
  python3 -B -c 'import ast,sys; ast.parse(open(sys.argv[1], encoding="utf-8").read())' "$ROOT/policy_xpolicylab/model_api/server.py"
  "$ROOT/policy_xpolicylab/model_api/start.sh" check-start
}

check_stop_all() {
  check_stop_one web "$OPS/web.pid" "-m web.server"
  check_stop_one scheduler "$OPS/scheduler.pid" "-m task_scheduler.server"
  check_stop_one policy-access "$OPS/policy.pid" "-m policy_xpolicylab.src.server"
  "$ROOT/policy_xpolicylab/model_api/start.sh" check-stop
}

check_restart_one() {
  local name="$1" pidfile="$2" signature="$3" probe="$4" rc
  if check_pid_file "$name" "$pidfile" "$signature"; then return; else rc=$?; fi
  [[ "$rc" == 3 ]] || return "$rc"
  if "$probe"; then
    echo "$name: service endpoint is reachable but no live managed PID is recorded in $pidfile; restart refused (no services stopped)" >&2
    return 1
  fi
}

reachable_web() {
  curl -sS --max-time 2 -o /dev/null "http://127.0.0.1:${WEB_PORT:-25541}/api/health" >/dev/null 2>&1
}

reachable_scheduler() {
  curl -sS --max-time 2 -o /dev/null -H "Authorization: Bearer ${SCHEDULER_TOKEN:-}" \
    "http://127.0.0.1:${SCHEDULER_PORT:-25560}/health" >/dev/null 2>&1
}

check_restart() {
  check_start
  check_restart_one web "$OPS/web.pid" "-m web.server" reachable_web
  check_restart_one scheduler "$OPS/scheduler.pid" "-m task_scheduler.server" reachable_scheduler
  check_restart_one policy-access "$OPS/policy.pid" "-m policy_xpolicylab.src.server" ready_policy
  "$ROOT/policy_xpolicylab/model_api/start.sh" check-restart
}

start_all() {
  load_config
  check_stop_all
  mkdir -p "$OPS"
  python3 "$REPO_ROOT/tools/prepare_workspace.py" --policy-only
  [[ -f "$ROOT/web/index.html" ]] || { echo "Missing $ROOT/web/index.html" >&2; return 1; }
  (cd "$ROOT" && python3 -c 'import task_scheduler.server; import policy_xpolicylab.src.server; import web.server')
  "$ROOT/policy_xpolicylab/model_api/start.sh" start
  start_one policy-access "$ROOT/policy_xpolicylab/start.sh" "$OPS/policy.pid" "$OPS/policy.log" \
    "-m policy_xpolicylab.src.server" ready_policy
  start_one scheduler "$ROOT/task_scheduler/start.sh" "$OPS/scheduler.pid" "$OPS/scheduler.log" \
    "-m task_scheduler.server" ready_scheduler
  start_web
}

stop_all() {
  # Check every target before the first TERM, including the shared SAM3 process.
  check_stop_all
  stop_one web "$OPS/web.pid" "-m web.server"
  stop_one scheduler "$OPS/scheduler.pid" "-m task_scheduler.server"
  stop_one policy-access "$OPS/policy.pid" "-m policy_xpolicylab.src.server"
  "$ROOT/policy_xpolicylab/model_api/start.sh" stop
}

case "${1:-}" in
  start) start_all ;;
  stop) load_config; stop_all ;;
  restart) check_restart; stop_all; start_all ;;
  check-restart) check_restart; echo "Console restart preflight passed (no services changed)" ;;
  status)
    load_config
    ready_policy && echo "policy-access: up" || echo "policy-access: down"
    "$ROOT/policy_xpolicylab/model_api/start.sh" status
    ready_scheduler && echo "scheduler: up" || echo "scheduler: down"
    ready_web && echo "web: http://127.0.0.1:${WEB_PORT:-25541}" || echo "web: down"
    ;;
  check)
    check_start
    echo "Console config/import check passed"
    ;;
  logs) tail -n 100 -f "$OPS/sam3.log" "$OPS/policy.log" "$OPS/scheduler.log" "$OPS/web.log" ;;
  -h|--help|help) echo "Usage: ./start.sh {start|stop|restart|status|logs|check|check-restart}" ;;
  *) echo "Usage: ./start.sh {start|stop|restart|status|logs|check|check-restart}" >&2; exit 2 ;;
esac
