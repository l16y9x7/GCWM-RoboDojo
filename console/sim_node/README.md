# sim_node

`sim_node` is the 63-side node agent. It owns node registration, GPU/host sampling, command forwarding, status aggregation, and reconnect reconciliation. It does not control Docker or launch Isaac Sim directly.

## Run

Copy `.env.example` to `.env`, set a stable `SIM_NODE_ID`, scheduler credentials, GPU indices, and runtime URL. Start the RoboDojo execution runtime first, then manage the node agent with:

```bash
./sim_node/start.sh check
./sim_node/start.sh start
./sim_node/start.sh status
./sim_node/start.sh logs
```

`sim_node/start.sh` also supports `stop` and `restart`. Running it without a command is equivalent to `start`. The manager writes its PID to `var/ops/sim_node.pid` and JSON logs to `var/ops/sim_node.log`. `status` reports both the local process state and the node state last observed through the configured scheduler URL; a running process alone does not mean that the node is registered or schedulable.

To remove one permanently rejected event from the local outbox, stop `sim_node` and run `./sim_node/start.sh clear-event <event_id>`. The command refuses to modify the journal while a matching agent process is running and removes only that pending event; use the event ID from the 63-side `sim_node` log. This is a recovery operation for a known stale event, not a general journal reset.

The current 63 deployment uses direct outbound HTTP to the 211 public gateway. Keep `SIM_NODE_TUNNEL_ENABLED=false`; no SSH endpoint is required.

## Deployment port layout

The RoboDojoGo web console and an authenticated node-to-scheduler HTTP gateway
use public 211-side port `25541`; Policy Access HTTP uses public port `25542`.
The scheduler stays on `127.0.0.1:25560`; 63 reaches it through the Web gateway
at `/_node`, using the scheduler bearer token. Policy observations and actions
continue directly through public `25542`. No SSH port or tunnel is required.

The standard 63 mapping is therefore:

```text
63 -> 211:25541/_node -> 211:127.0.0.1:25560   authenticated control/results
63 -> 211:25542                         policy observations/actions
```

The gateway accepts only node control and result endpoints and checks the
scheduler bearer token before forwarding requests. Artifact and video bodies
are streamed through the gateway without buffering the full upload in memory.

The agent expects the RoboDojo execution runtime to be available before a node becomes schedulable. If it cannot reach a ready runtime or any configured GPU, it registers as `degraded` and reports runtime-reported workstations as unavailable. The scheduler must not assign work until the node reports `online` and the runtime reports all workstations ready. Host snapshots include GPU memory/utilization samples, compute-process rows, and their sample timestamps. If the manager reports that 211 registration is unavailable, confirm the 211 scheduler is listening and that the local port in `SIM_NODE_SCHEDULER_URL` is included as a local port in `SIM_NODE_TUNNEL_FORWARDS`.

The workstation count is configured in the 211 console (1-30). This agent
fetches the desired count over its outbound scheduler connection and applies it
to the local runtime. The runtime status then reports the effective stations;
active stations above a reduced count drain before disappearing.

GPU memory is considered stable only after the configured number of consecutive samples fit within `SIM_NODE_MEMORY_STABLE_DELTA_MIB` from lowest to highest free-memory reading. Stability starts false and is recalculated from `nvidia-smi`; a missing GPU sample makes that pool ineligible.

## RoboDojo runtime HTTP contract

The local runtime API is owned by the RoboDojo simulation execution layer. The initial contract used by this client is:

| Method and path | Contract |
| --- | --- |
| `GET /v1/runtime/status` | Returns `ready`, one ready/running process per configured GPU, `resource_pools`, and `workstations` snapshots |
| `POST /v1/runtime/commands` | Accepts the scheduler command envelope; `command_id` must be idempotent; returns `{"accepted": true}` after durable acceptance |
| `GET /v1/runtime/events?timeout_s=0` | Returns pending `events` without deleting them; each has a stable `event_id`, scheduler event name, and original execution identity |
| `POST /v1/runtime/events/ack` | Accepts `{"event_ids":[...]}` only after `sim_node` has durably put the events in its local outbox |

Each configured workstation must appear in the status response, for example:

```json
{
  "ready": true,
  "processes": [{"process_id": "proc-2", "gpu_index": "2", "state": "running"}],
  "resource_pools": [{"gpu_id": "GPU-uuid", "memory_stable": true}],
  "workstations": [{
    "workstation_id": "sim-node-63-gpu-2-ws-01",
    "gpu_index": "2",
    "process_id": "proc-2",
    "state": "idle"
  }]
}
```

Runtime events are forwarded without generating replacement task identities. Supported scheduler events are `execution_preparing`, `scene_ready`, `execution_started`, `resource_stable`, `execution_finished`, `execution_failed`, `execution_stopped`, and `execution_released`. `scene_ready` means the simulator scene is initialized; `execution_started` means the policy episode has emitted its start signal, and that timestamp starts the task runtime counter. An `execution_finished` event carries the simulator's success/failure verdict; `execution_failed` means the simulator or policy exchange ended with a runtime error. Other runtime events remain in local logs for diagnosis.

## Recovery behavior

- Received scheduler commands are journaled in `SIM_NODE_STATE_PATH`.
- Only `start_execution`, `stop_execution`, and `reconcile_node` commands addressed to this node are forwarded. Start/stop commands must name a configured workstation; a start command's GPU resource pool must match that workstation.
- The runtime receives the original `command_id`; repeated delivery is safe only when the runtime honors command idempotency.
- Runtime events are acknowledged only after being written to the local SQLite outbox. Outgoing events remain there until the scheduler confirms acceptance. Stable event IDs allow duplicate suppression on both sides.
- An API interruption does not cause the agent to invent a new execution or retry a task under a new ID.
- `reconcile_node` is passed to the runtime; its execution reports are returned to the scheduler as-is, alongside current GPU snapshots.

Logs are JSON lines. Important boundary events include node registration/heartbeat, runtime commands, outbox delivery, and reconciliation results.
