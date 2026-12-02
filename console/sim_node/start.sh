#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
OPS_DIR="$PROJECT_DIR/var/ops"
PID_FILE="$OPS_DIR/sim_node.pid"
LOG_FILE="$OPS_DIR/sim_node.log"

load_config() {
  local file="$SCRIPT_DIR/.env"
  [[ -f "$file" ]] || { echo "Missing config: $file" >&2; return 1; }
  set -a
  # shellcheck disable=SC1090
  source "$file"
  set +a
  export PYTHONUNBUFFERED=1
}

matches_agent() {
  local pid="$1"
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" | grep -Fq -- "-m sim_node.server" || return 1
  [[ "$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)" == "$PROJECT_DIR" ]]
}

managed_pid() {
  [[ -s "$PID_FILE" ]] || return 1
  local pid
  pid="$(<"$PID_FILE")"
  kill -0 "$pid" 2>/dev/null && matches_agent "$pid" || return 1
  printf '%s\n' "$pid"
}

find_agent_pid() {
  local pid
  while read -r pid; do
    printf '%s\n' "$pid"
    return 0
  done < <(find_agent_pids)
  return 1
}

find_agent_pids() {
  local cmdline pid
  for cmdline in /proc/[0-9]*/cmdline; do
    [[ -r "$cmdline" ]] || continue
    pid="${cmdline#/proc/}"
    pid="${pid%/cmdline}"
    if matches_agent "$pid"; then
      printf '%s\n' "$pid"
    fi
  done
}

check_config() {
  (cd "$PROJECT_DIR" && python3 -m sim_node.server --check-config)
  if [[ "${SIM_NODE_TUNNEL_ENABLED:-false}" =~ ^(1|true|yes)$ ]]; then
    [[ -n "${SIM_NODE_SCHEDULER_TOKEN:-}" ]] || {
      echo "SIM_NODE_SCHEDULER_TOKEN is required when the SSH tunnel is enabled" >&2
      return 1
    }
    command -v ssh >/dev/null || { echo "ssh is required when SIM_NODE_TUNNEL_ENABLED is enabled" >&2; return 1; }
    if [[ -n "${SIM_NODE_TUNNEL_KEY:-}" ]]; then
      local key_path="${SIM_NODE_TUNNEL_KEY/#\~/$HOME}"
      [[ -r "$key_path" ]] || { echo "SSH key is not readable: $key_path" >&2; return 1; }
    fi
    local scheduler_port
    scheduler_port="$(python3 -c 'from urllib.parse import urlsplit; import os; print(urlsplit(os.environ["SIM_NODE_SCHEDULER_URL"]).port or 80)')"
    python3 - "$scheduler_port" "${SIM_NODE_TUNNEL_FORWARDS:-}" <<'PY'
import sys

scheduler_port = int(sys.argv[1])
local_ports = {int(item.split(":", 1)[0]) for item in sys.argv[2].split(",") if item.strip()}
if scheduler_port not in local_ports:
    raise SystemExit(
        f"SIM_NODE_SCHEDULER_URL uses local port {scheduler_port}, "
        "but that port is missing from SIM_NODE_TUNNEL_FORWARDS"
    )
PY
  fi
  echo "sim_node configuration and launch prerequisites passed"
}

scheduler_node_state() {
  local response
  response="$(curl -fsS --max-time 3 \
    -H "Authorization: Bearer ${SIM_NODE_SCHEDULER_TOKEN:-}" \
    "${SIM_NODE_SCHEDULER_URL%/}/v1/nodes/${SIM_NODE_ID}")" || return 1
  python3 -c 'import json,sys; print(json.load(sys.stdin).get("state", "unknown"))' <<<"$response"
}

start_agent() {
  mkdir -p "$OPS_DIR"
  local -a existing_pids=()
  mapfile -t existing_pids < <(find_agent_pids)
  if ((${#existing_pids[@]} > 0)); then
    if ((${#existing_pids[@]} == 1)); then
      echo "sim_node already running (PID ${existing_pids[0]})"
    else
      echo "multiple sim_node processes are already running: ${existing_pids[*]}" >&2
      echo "Run ./sim_node/start.sh restart to clean them up before starting." >&2
      return 1
    fi
    return 0
  fi
  rm -f "$PID_FILE"
  check_config
  (cd "$PROJECT_DIR" && exec nohup python3 -u -m sim_node.server) >>"$LOG_FILE" 2>&1 </dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$PID_FILE"
  for _ in {1..30}; do
    if ! kill -0 "$pid" 2>/dev/null || ! matches_agent "$pid"; then
      rm -f "$PID_FILE"
      echo "sim_node exited during startup; see $LOG_FILE" >&2
      return 1
    fi
    local state
    if state="$(scheduler_node_state 2>/dev/null)" && [[ "$state" == "online" || "$state" == "degraded" ]]; then
      echo "sim_node running (PID $pid); 211 node state: $state"
      [[ "$state" == "online" ]] || echo "runtime is not ready yet; inspect node metadata and $LOG_FILE"
      return 0
    fi
    sleep 1
  done
  echo "sim_node process is running (PID $pid), but 211 has not confirmed registration." >&2
  echo "Check that 211 scheduler is running and the SSH forward includes the scheduler port; see $LOG_FILE" >&2
  return 1
}

stop_agent() {
  local -a pids=()
  mapfile -t pids < <(find_agent_pids)
  if ((${#pids[@]} > 0)); then
    local pid
    for pid in "${pids[@]}"; do
      kill -TERM "$pid" 2>/dev/null || true
    done
    local stopped=false
    for _ in {1..30}; do
      stopped=true
      for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          stopped=false
          break
        fi
      done
      [[ "$stopped" == true ]] && break
      sleep 1
    done
    if [[ "$stopped" != true ]]; then
      echo "sim_node process(es) did not stop: ${pids[*]}" >&2
      return 1
    fi
    rm -f "$PID_FILE"
    echo "sim_node stopped (${#pids[@]} process(es))"
  else
    rm -f "$PID_FILE"
    echo "sim_node is not running under this manager"
  fi

  stop_orphaned_tunnels
  wait_forwards_closed
}

stop_orphaned_tunnels() {
  [[ "${SIM_NODE_TUNNEL_ENABLED:-false}" =~ ^(1|true|yes)$ ]] || return 0
  python3 - "$SIM_NODE_TUNNEL_TARGET" "${SIM_NODE_TUNNEL_FORWARDS:-}" <<'PY'
import os
import signal
import sys
import time

target, forwards = sys.argv[1:]
local_ports = {
    int(entry.split(':', 1)[0])
    for entry in forwards.split(',') if entry.strip()
}

def forward_local_port(spec):
    parts = spec.split(':')
    if parts and parts[0].isdigit():
        return int(parts[0])
    if len(parts) > 1 and parts[1].isdigit():
        return int(parts[1])
    return None

matches = []
for entry in os.listdir('/proc'):
    if not entry.isdigit():
        continue
    pid = int(entry)
    try:
        argv = open(f'/proc/{pid}/cmdline', 'rb').read().decode().split('\0')
        argv = [arg for arg in argv if arg]
        exe = os.path.basename(argv[0]) if argv else ''
    except (OSError, UnicodeError):
        continue
    if exe != 'ssh' or '-NT' not in argv or target not in argv:
        continue
    actual_forwards = []
    for index, arg in enumerate(argv):
        if arg == '-L' and index + 1 < len(argv):
            actual_forwards.append(argv[index + 1])
        elif arg.startswith('-L') and len(arg) > 2:
            actual_forwards.append(arg[2:])
    if local_ports.intersection(
        port for spec in actual_forwards
        if (port := forward_local_port(spec)) is not None
    ):
        matches.append(pid)

for pid in matches:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
if matches:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        alive = []
        for pid in matches:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
        if not alive:
            break
        time.sleep(0.2)
    if alive:
        print('Could not stop matching SSH tunnel PID(s): ' + ', '.join(map(str, alive)), file=sys.stderr)
        raise SystemExit(1)
    print(f"stopped {len(matches)} orphaned sim_node SSH tunnel(s)")
PY
}

wait_forwards_closed() {
  [[ "${SIM_NODE_TUNNEL_ENABLED:-false}" =~ ^(1|true|yes)$ ]] || return 0
  local ports
  ports="$(python3 - <<'PY'
import os
print(' '.join(item.split(':', 1)[0] for item in os.environ.get('SIM_NODE_TUNNEL_FORWARDS', '').split(',') if item.strip()))
PY
  )"
  local attempt port busy
  for attempt in {1..10}; do
    busy=""
    for port in $ports; do
      if ss -H -ltn "sport = :$port" 2>/dev/null | grep -q .; then
        busy+=" $port"
      fi
    done
    [[ -z "$busy" ]] && { echo "SSH forwarding ports released"; return 0; }
    sleep 1
  done
  echo "Forwarding port(s) still listening:$busy; inspect with: ss -ltnp" >&2
  return 1
}

show_status() {
  local -a pids=()
  mapfile -t pids < <(find_agent_pids)
  if ((${#pids[@]} == 1)); then
    local pid="${pids[0]}"
    echo "sim_node: running (PID $pid)"
    local state
    if state="$(scheduler_node_state 2>/dev/null)"; then
      echo "211 registration: $state"
    else
      echo "211 registration: unavailable through configured scheduler URL"
      echo "Check the 211 scheduler and the SSH forward for ${SIM_NODE_SCHEDULER_URL}"
    fi
  elif ((${#pids[@]} > 1)); then
    echo "sim_node: multiple processes running (PIDs ${pids[*]})"
    echo "Run ./sim_node/start.sh restart to clean them up."
  else
    rm -f "$PID_FILE"
    echo "sim_node: stopped"
  fi
  echo "log: $LOG_FILE"
}

show_logs() {
  mkdir -p "$OPS_DIR"
  touch "$LOG_FILE"
  tail -n 100 -f "$LOG_FILE"
}

clear_event() {
  local event_id="${1:-}"
  [[ -n "$event_id" ]] || { echo "Usage: ./start.sh clear-event <event_id>" >&2; return 2; }
  if [[ $# -ne 1 ]]; then
    echo "Usage: ./start.sh clear-event <event_id>" >&2
    return 2
  fi
  local -a pids=()
  mapfile -t pids < <(find_agent_pids)
  if ((${#pids[@]} > 0)); then
    echo "Stop sim_node first (PIDs ${pids[*]}); outbox cleanup is refused while it is running" >&2
    return 1
  fi
  (cd "$PROJECT_DIR" && python3 - "$event_id" <<'PY'
import sys

from sim_node.config import SimNodeConfig
from sim_node.journal import NodeJournal

event_id = sys.argv[1]
config = SimNodeConfig.from_env()
journal = NodeJournal(config.state_path)
try:
    if not journal.remove_pending_event(event_id):
        raise SystemExit(f"No pending outbox event found: {event_id}")
finally:
    journal.close()
print(f"Removed pending outbox event: {event_id}")
PY
  )
}

usage() {
  echo "Usage: ./start.sh {start|stop|restart|status|logs|check|clear-event <event_id>}"
}

action="${1:-start}"
case "$action" in
  start|stop|restart|status|check|clear-event) load_config ;;
esac
if [[ -n "${SIM_NODE_SYSTEMD_UNIT:-}" ]]; then
  case "$action" in start|stop|restart) exec systemctl "$action" "$SIM_NODE_SYSTEMD_UNIT" ;; esac
fi
case "$action" in
  start)
    start_agent
    ;;
  stop)
    stop_agent
    ;;
  restart)
    stop_agent
    start_agent
    ;;
  status)
    show_status
    ;;
  logs)
    show_logs
    ;;
  check)
    check_config
    ;;
  clear-event)
    clear_event "${@:2}"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
