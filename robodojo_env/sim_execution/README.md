# RoboDojo Simulation Execution Runtime

This host-side runtime owns only containers created with the
`com.robodojo-go-sim.managed=true` Docker label. It exposes the local API on
`127.0.0.1:25600` for `sim_node`; it does not open a public port or touch
unmanaged containers/processes.

## Host Setup

Copy `.env.example` to `.env`, then set the actual asset directory,
result/cache paths, GPU indices, and public Policy Access URL.
`SIM_EXEC_RESULT_API_URL` points at the authenticated result gateway on the
211 public Web port `25541` (path `/_node`);
`SIM_EXEC_RESULT_API_TOKEN` must match the scheduler bearer token. Build the
image from this RoboDojo checkout once:

```bash
cp sim_execution/.env.example sim_execution/.env
./sim_execution/start.sh check
./sim_execution/start.sh build
./sim_execution/start.sh start
./sim_execution/start.sh status
```

The 211 scheduler stores a default workstation count (1–30) and optional limits for
individual GPU resource pools (0–30). At startup the runtime waits for `sim_node`
to fetch the limits over the outbound scheduler connection. A limit of zero stops
new assignments and stops the GPU's managed container once outstanding work has
been released. Raising the limit starts that container again.

Set `DOCKER_HOST` in the 63 runtime's `.env` to use a project-specific Docker socket.
The Docker daemon's data root determines where images and container layers are stored.
The asset, cache, and result bind mounts use their respective `SIM_EXEC_*` host paths.
Node 63 uses `SIM_EXEC_GPU_DEVICE_MODE=cdi` to bind each container to
`nvidia.com/gpu=<index>`. Other hosts can use the default `gpus` mode.
At `1`, each execution follows the existing single-env path.
Above `1`, the scheduler gives each start command the expected wave size. A wave
may contain multiple tasks when it uses one policy and one GPU resource pool. The
runtime groups members by task and seed, then starts one vectorized RoboDojo eval
worker per group. Same-task members share one Isaac process; different task groups
run as separate processes concurrently on that GPU. `SIM_EXEC_WAVE_COLLECT_TIMEOUT_S`
defaults to 120 seconds and bounds collection of the wave's explicitly scheduled
members. Scene preparation and policy waits do not use elapsed-time timeouts to
declare an episode failed; operators can inspect the elapsed runtime and stop a
stalled execution explicitly. Each workstation keeps its own policy session and
layout identity.
A canceled slot is stopped on its own; stopping every slot terminates every worker
in the mixed wave. Workstations are released only after all group workers exit and
GPU memory is stable, so the next wave waits for complete cleanup. Isaac Sim is
therefore launched per task group for each wave, not kept resident across waves.

Different-task waves use more than one Isaac process on the same GPU, so their
combined memory use can exceed a same-task vector wave. Start validation at low
concurrency and increase the workstation pool only after observing GPU memory and
successful release of all task groups.

The wave path uses `EvalEnv`'s vectorized task setup but routes observations and
actions through separate policy sessions. It forces `EVAL_NUM` to the wave size
so one process cannot reuse ended policy sessions for a second evaluation
batch. RoboDojo writes a native batch report; the runtime splits its per-env
verdicts and videos into one result record per scheduler execution. The policy
access service must allow one session per occupied workstation.

For a first deployment test, leave the workstation setting at `1` and run a
single task to confirm the unchanged path. Then set it to `2`, restart the
simulation runtime and `sim_node`, and submit both a same-task batch and a batch
with two different tasks. The same-task wave should use one Isaac process; the
mixed-task wave should start one process per task/seed group. Verify both
workstations return to idle before increasing concurrency.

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
`SIM_EXEC_POLICY_ACCESS_URL` (the 211 public Policy Access endpoint), binds it to the execution identity, and passes
the session ID and access URL to RoboDojo. Simulator-owned episode loops keep
the observation/action behavior; the model-client adapter sends observations
to the session API and polls that session for actions. A `wait` response keeps
the eval loop polling, an action is returned to the existing `take_action`
path, and an explicit episode-finished response ends policy generation before
RoboDojo judges the scene.

Policy session creation, observation uploads, action polling, and session end
all use `SIM_EXEC_POLICY_ACCESS_URL` directly. They do not use the scheduler
gateway or a policy WebSocket. RoboDojo's CLI still requires a syntactically valid
policy host and port; the runtime supplies an inert placeholder for those CLI
arguments, while the session adapter sends all policy traffic to Policy Access.
In this API mode, `policy_name` (or the `SIM_EXEC_POLICY_NAME` override) is a
label for execution metadata and result paths. Neither `deploy.py` nor
`deploy.yml` under `XPolicyLab/policy/<name>` is read or required. Single-session
runs use `src/eval_client/session_eval.py`; vector runs use `wave_eval.py`.
Adding a policy on the policy server does not require copying its package to
the simulator, downloading it when a task is claimed, or rebuilding the simulator
image. Direct WebSocket evaluation still uses the policy's XPolicyLab adapter.

To upgrade an existing simulator to this behavior, deploy the updated simulator
source, rebuild its image, then recreate its managed containers after active
jobs have stopped. Restarting containers from an old image does not update the
launch checks or episode loops. Future policy additions need no such image update.

## Capacity Boundary

The runtime does not reset a live `TaskEnv` to switch task classes. It creates
separate task-group workers for a mixed wave, while preserving vectorization
within each group. It does not create extra workstations or report capacity
beyond the scheduler's configured pool.
