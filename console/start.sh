#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
export PYTHONPATH="$ROOT:$REPO_ROOT/src:$REPO_ROOT/robodojo_env:$REPO_ROOT/robodojo_env/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
OPS="$ROOT/var/ops"
mkdir -p "$OPS"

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

ready_policy() { bash -c "</dev/tcp/127.0.0.1/${POLICY_ACCESS_PORT:-25551}" >/dev/null 2>&1; }
ready_scheduler() {
  curl -fsS --max-time 2 -H "Authorization: Bearer ${SCHEDULER_TOKEN:-}" \
    "http://127.0.0.1:${SCHEDULER_PORT:-25560}/health" >/dev/null 2>&1
}
ready_web() {
  curl -sS --max-time 2 "http://127.0.0.1:${WEB_PORT:-25541}/api/health" 2>/dev/null |
    python3 -c 'import json,sys; raise SystemExit(0 if json.load(sys.stdin).get("status") in {"ok","degraded"} else 1)' >/dev/null 2>&1
}

start_one() {
  local name="$1" entry="$2" pidfile="$3" logfile="$4" signature="$5" probe="$6"
  if [[ -s "$pidfile" ]] && kill -0 "$(<"$pidfile")" 2>/dev/null && matches "$(<"$pidfile")" "$signature"; then
    echo "$name already running (PID $(<"$pidfile"))"
    return
  fi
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
    kill -0 "$pid" 2>/dev/null || { rm -f "$pidfile"; echo "$name failed; see $logfile" >&2; return 1; }
    "$probe" && { echo "$name ready (PID $pid)"; return; }
    sleep 1
  done
  echo "$name startup timed out; see $logfile" >&2
  return 1
}

start_web() {
  local pidfile="$OPS/web.pid" logfile="$OPS/web.log" signature="-m web.server"
  if [[ -s "$pidfile" ]] && kill -0 "$(<"$pidfile")" 2>/dev/null; then
    local existing_pid
    existing_pid="$(<"$pidfile")"
    if matches "$existing_pid" "$signature"; then
      echo "web already running (PID $existing_pid)"
      return
    fi
    if matches "$existing_pid" "http.server ${WEB_PORT:-25541}" && matches "$existing_pid" "$ROOT/web"; then
      kill -TERM "$existing_pid"
      for _ in {1..10}; do
        kill -0 "$existing_pid" 2>/dev/null || break
        sleep 1
      done
    fi
  fi
  rm -f "$pidfile"
  if ready_web; then echo "web already reachable (not started by this script)"; return; fi
  (cd "$ROOT" && exec setsid nohup python3 -u -m web.server) >>"$logfile" 2>&1 </dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$pidfile"
  for _ in {1..10}; do
    kill -0 "$pid" 2>/dev/null || { rm -f "$pidfile"; echo "web failed; see $logfile" >&2; return 1; }
    ready_web && { echo "web ready at http://127.0.0.1:${WEB_PORT:-25541}"; return; }
    sleep 1
  done
  echo "web startup timed out; see $logfile" >&2
  return 1
}

stop_one() {
  local name="$1" pidfile="$2" signature="$3"
  [[ -s "$pidfile" ]] || { echo "$name not managed here"; return; }
  local pid
  pid="$(<"$pidfile")"
  if ! kill -0 "$pid" 2>/dev/null || ! matches "$pid" "$signature"; then
    rm -f "$pidfile"
    echo "$name PID file was stale"
    return
  fi
  kill -TERM "$pid"
  for _ in {1..15}; do
    if ! kill -0 "$pid" 2>/dev/null; then rm -f "$pidfile"; echo "$name stopped"; return; fi
    sleep 1
  done
  echo "$name did not stop; PID $pid retained" >&2
  return 1
}

start_all() {
  load_config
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
  local web_pidfile="$OPS/web.pid"
  if [[ -s "$web_pidfile" ]] && kill -0 "$(<"$web_pidfile")" 2>/dev/null &&
      matches "$(<"$web_pidfile")" "http.server ${WEB_PORT:-25541}" &&
      matches "$(<"$web_pidfile")" "$ROOT/web"; then
    kill -TERM "$(<"$web_pidfile")"
    rm -f "$web_pidfile"
    echo "web stopped"
  else
    stop_one web "$web_pidfile" "-m web.server"
  fi
  stop_one scheduler "$OPS/scheduler.pid" "-m task_scheduler.server"
  stop_one policy-access "$OPS/policy.pid" "-m policy_xpolicylab.src.server"
  "$ROOT/policy_xpolicylab/model_api/start.sh" stop
}

case "${1:-}" in
  start) start_all ;;
  stop) load_config; stop_all ;;
  restart) load_config; stop_all; start_all ;;
  status)
    load_config
    ready_policy && echo "policy-access: up" || echo "policy-access: down"
    "$ROOT/policy_xpolicylab/model_api/start.sh" status
    ready_scheduler && echo "scheduler: up" || echo "scheduler: down"
    ready_web && echo "web: http://127.0.0.1:${WEB_PORT:-25541}" || echo "web: down"
    ;;
  check)
    load_config
    [[ -f "$ROOT/web/index.html" ]]
    (cd "$ROOT" && python3 -c 'import task_scheduler.server; import policy_xpolicylab.src.server; import web.server')
    python3 -m py_compile "$ROOT/policy_xpolicylab/model_api/server.py"
    echo "Console config/import check passed"
    ;;
  logs) tail -n 100 -f "$OPS/sam3.log" "$OPS/policy.log" "$OPS/scheduler.log" "$OPS/web.log" ;;
  -h|--help|help) echo "Usage: ./start.sh {start|stop|restart|status|logs|check}" ;;
  *) echo "Usage: ./start.sh {start|stop|restart|status|logs|check}" >&2; exit 2 ;;
esac
