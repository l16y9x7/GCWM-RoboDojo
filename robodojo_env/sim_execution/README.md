# RoboDojo Simulation Execution Runtime

This host-side runtime owns only containers created with the
`com.robodojo-go-sim.managed=true` Docker label. It exposes the local API on
`127.0.0.1:25600` for `sim_node`; it does not open a public port or touch
unmanaged containers/processes.

## Host Setup

Copy `.env.example` to `.env`, then set the actual existing asset directory,
result/cache paths, GPU indices, and the policy WebSocket URL forwarded through
the node tunnel. `SIM_EXEC_RESULT_API_URL` points at the 211 scheduler/result
API through the existing `sim_node` SSH forward (default `127.0.0.1:25542`);
`SIM_EXEC_RESULT_API_TOKEN` must match the scheduler bearer token. Build the
image from this RoboDojo checkout once:

```bash
cp sim_execution/.env.example sim_execution/.env
./sim_execution/start.sh check
./sim_execution/start.sh build
./sim_execution/start.sh start
./sim_execution/start.sh status
```

The 211 scheduler owns the desired workstation count (1-30). `sim_node` reads
it over the existing outbound scheduler connection and applies it to the local
runtime; the runtime environment does not set a fixed workstation capacity.
During shrink, active stations drain and remain visible until their executions
are released.
At `1`, each execution follows the existing single-env path.
Above `1`, the scheduler gives each start command the expected wave size. The
runtime starts one RoboDojo eval process only after it has collected that many
same-task, same-policy assignments, with one vector environment and one policy
session per workstation. `SIM_EXEC_WAVE_COLLECT_TIMEOUT_S` defaults to 120
seconds and bounds collection of the wave's explicitly scheduled members.
Environments step independently inside
that process. A canceled slot is stopped on its own;
the remaining slots continue. Every slot is released only after the whole eval
process exits and GPU memory is stable, so the next wave starts after full-wave
cleanup. Isaac Sim is therefore launched once per wave, not kept resident across
waves.

The wave path uses `EvalEnv`'s vectorized task setup but routes observations and
actions through separate policy sessions. It forces `EVAL_NUM` to the wave size
so one process cannot reuse ended policy sessions for a second evaluation
batch. RoboDojo writes a native batch report; the runtime splits its per-env
verdicts and videos into one result record per scheduler execution. The policy
access service must allow one session per occupied workstation.

For a first deployment test, leave both workstation settings at `1` and run a
single task to confirm the unchanged path. Then set both settings to `2`, restart
the simulation runtime and `sim_node`, and submit a same-task batch with at least
two pending items. The first item launches alone after the collection timeout
when no second assignment arrives; with two assignments, both run in one Isaac
process. The full wave must finish and release before the next wave is accepted.

`execution_started` comes from an optional marker written by `EvalEnv`
immediately before the policy episode call, after scene setup and reset. This
excludes Isaac startup and scene loading from item duration. The GPU
`resource_stable` event requires the configured consecutive free-memory samples
to remain within the configured MiB delta; if stability is not observed, the
runtime does not report a false stable event.

The native RoboDojo `_result.json` is the verdict source. The execution runtime
registers it in the 211 result store under
`<BATCH_RESULTS_ROOT>/<batch_id>/results/<simulation_run_id>/`, together with
the compatibility sidecars written by 211. The native report, videos and
execution log upload on a background thread, so artifact transfer does not hold
the workstation. Artifact status is independent of task success. See
`RoboDojoGo/结果与产物管理层设计.md` for the manifest and API contract.

Stop and inspect only managed resources:

```bash
./sim_execution/start.sh stop
./sim_execution/start.sh containers
./sim_execution/start.sh logs
```

`restart` recreates this runtime's managed GPU containers, refreshing their
Docker device mappings after an NVML/driver failure. Results and caches live in
host-mounted directories and are kept. Run it only after stopping active jobs;
it does not reduce the configured workstation count or touch unmanaged
containers.

## Runtime API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Manager liveness |
| `GET` | `/v1/runtime/status` | GPU runtime containers and configured workstations |
| `POST` | `/v1/runtime/commands` | Idempotent `start_execution`, `stop_execution`, `reconcile_node` |
| `GET` | `/v1/runtime/events?timeout_s=0` | Read unacknowledged events |
| `POST` | `/v1/runtime/events/ack` | Acknowledge events after `sim_node` journals them |

Set `SIM_EXEC_TOKEN` and the matching `SIM_NODE_RUNTIME_TOKEN` together to
enable bearer authentication. The runtime persists command IDs, execution
state, and events in SQLite; duplicate command IDs with changed payloads are
rejected. After a manager restart, an execution whose outcome cannot be proven
is held unhealthy and reported as `unknown`; it is never automatically rerun.

For each batch execution, the runtime creates a policy session through
`SIM_EXEC_POLICY_ACCESS_URL`, binds it to the execution identity, and passes
the session ID and access URL to RoboDojo. RoboDojo's existing eval loop keeps
its observation/action behavior; its model-client adapter sends observations
to the session API and polls that session for actions. A `wait` response keeps
the eval loop polling, an action is returned to the existing `take_action`
path, and an explicit episode-finished response ends policy generation before
RoboDojo judges the scene.

Keep `SIM_EXEC_POLICY_WS_URL` at the 63-side tunnel URL
`ws://127.0.0.1:25053` because the RoboDojo launch command still requires a
policy host and port. The policy service itself listens on 211 at
`127.0.0.1:50053`; its server-side port must not replace the local forwarded
port. `SIM_EXEC_POLICY_NAME` can map a scheduler `policy_id` to the
corresponding `XPolicyLab/policy/<name>` directory when the IDs differ.

## Capacity Boundary

The runtime reserves one task at a time per GPU. It does not create extra
workstations, reset a live `TaskEnv` for another task, or report unsupported
in-process concurrency as available. A later milestone can add a resident
Isaac worker after task environment construction, close/reset behavior, and
cross-task isolation are verified against RoboDojo itself.
