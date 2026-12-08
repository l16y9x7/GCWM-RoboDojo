# CustomBenchmark

Independent manipulation benchmark (`custom10`, version `0.1.0`) with an Isaac
simulation worker and XPolicyLab policy adapters. All ten tasks have task code, functional assets and scoring. The nine-task
expansion passed complete positive/negative physics fixtures at seed 0 / layout 0;
its immutable asset release is `custom10-alltasks-20261208T081340Z`.
All ten tasks are `ready` in `manifest.json`, the scheduling authority.
See `VALIDATION.md` for evidence and the narrower scope of these checks.

Version 0.1.0 of task 9 uses fixed target relations with 15 initial layouts. The
original design also calls for varying the language constraints; that extension
is retained in `design_description` and is not implemented in this release.

The live baseline already routes custom work to a single workstation on GPU 3
of host 63. Users have run task 9 through that console. This expansion creates
no console batch and invokes no real policy or LLM during environment acceptance.

The local code now also supports **shared GPU scheduling**, described in
[`SHARED_SCHEDULING.md`](SHARED_SCHEDULING.md). This mode has not been deployed:
the current console still uses the fixed GPU-3 route until an explicit release.
Shared mode lets the existing scheduler choose among configured GPUs for either
benchmark; a GPU serves only one benchmark at a time. Custom trials still use
separate cold containers, not a shared RoboDojo resident simulation world.

## Task implementation and layout coverage

| No. | Task ID | Implementation | Deterministic layouts |
| --- | --- | --- | --- |
| 1 | `match_containers_and_lids` | `tasks/generalization.py` | 3 seeds × 3 layouts |
| 2 | `retrieve_from_storage_rack` | `tasks/generalization.py` | 3 seeds × 3 layouts |
| 3 | `restore_compartment_positions` | `tasks/memory_packing.py` | 3 seeds × 3 layouts |
| 4 | `remembered_order_sorting` | `tasks/memory_packing.py` | 3 seeds × 3 layouts |
| 5 | `insert_slider_into_rail` | `tasks/assembly.py` | 3 seeds × 3 layouts |
| 6 | `connect_plates_with_pin` | `tasks/assembly.py` | 3 seeds × 3 layouts |
| 7 | `assemble_two_level_shelf` | `tasks/assembly.py` | 3 seeds × 3 layouts |
| 8 | `partition_pack_close_box` | `tasks/memory_packing.py` | 3 seeds × 3 layouts |
| 9 | `arrange_tableware_relations` | `tasks/tableware_relations.py` | 3 seeds × 5 layouts, existing baseline |
| 10 | `sort_by_comparative_conditions` | `tasks/generalization.py` | 3 seeds × 3 layouts |

There are 96 layout files: 81 new layouts and the 15 existing task-9 layouts.
The new assets use compound collision geometry for cavities, compartments,
guides, holes and separate assembly components. They are functional procedural
assets, not a claim that all originally researched/downloaded meshes are used.

Tasks 3 and 4 start in a read-only preview. The first attempted action confirms
the preview and is intercepted without applying it to the robot; the runtime
then shuffles the objects or hides the order card. Subsequent observations carry
the execution instruction and current RGB views. Private mappings, order,
object poses and scoring diagnostics stay on the evaluator side. The policy
may retain what it observed during the preview. Identical packing dividers are
interchangeable, but two dividers cannot satisfy the same slot twice.

## Boundaries

- Task specifications and NumPy scoring live in `src/custom_benchmark/tasks`.
- `simulation` owns observations, joint control, contacts, physics time and
  recording. Ground-truth object state is used for scoring, not policy input.
- `runtime` contains the necessary simulation foundation as a local snapshot.
  It imports no source from another checkout. Its MIT notice and per-file source
  and destination hashes are retained in `runtime/vendor_manifest.json`.
- `XPolicyLab` is a pinned communication subset, with its file manifest. Policy
  models run in their own server/session. No policy weights are in this project.
- `services` exposes the node runtime HTTP contract. A runtime must share the
  existing host's GPU allocator; registering the same physical GPU again is not
  supported. Deployment defaults to disabled until routing and assets are verified.

## Distribution and dependencies

Distribute this entire directory, including `runtime`, `XPolicyLab`, manifests,
and configuration files. For development use `pip install -e '.[test,policy]'`;
a wheel containing only `src` is not a complete simulator distribution.

The migration Dockerfile reuses a verified, installed Isaac dependency image,
moves the third-party SDKs into `/opt/custom-benchmark-sdk`, updates their editable
imports, and removes `/workspace/RoboDojo`. This is a standalone runtime migration,
not a fresh rebuild of Isaac dependencies. The inherited conda environment name
is retained. The pinned base image ID and SDK migration report document this.

## Storage on host 63

`assets.json` is authoritative for the selected release. Code is deployed to `/data3/CustomBenchmark`.
All new sources, generated bundles, asset releases, validation and evaluation
results belong under `/data2/skylar/custom-benchmark`. The asset release contains
the imported robot/table/scene dependencies; workers do not mount the original
project or the original asset tree. Preserve sources and source/license/hash
records. Runtime assets are mounted read-only.

The expansion candidate is stored at
`/data2/skylar/custom-benchmark/assets/releases/custom10-alltasks-20261208T081340Z`.
Its inventory has 3,297 files, including 576 generated task objects; 255 files
from the old baseline remain byte-identical. All 1,176 USD/USDZ roots passed
dependency-closure validation. These asset checks do not replace physical
acceptance or switch the live worker to the candidate.

Build future assets on 63 into a new generated directory, then validate and
publish a new release. Do not overwrite the validated release in place:

```bash
python tools/build_tableware_assets.py --assets spoon \
  --output /data2/skylar/custom-benchmark/generated/CANDIDATE/Assets/Object/CustomBenchmark
python tools/build_tableware_layouts.py \
  --reference-layout /data2/skylar/custom-benchmark/assets/releases/custom10-v0.1.0/Assets/Eval_Layout/CustomBenchmark/arx_x5/0/arrange_tableware_relations_0.json \
  --output-assets /data2/skylar/custom-benchmark/generated/CANDIDATE/Assets

# Build the nine new task families on host 63 into a separate candidate tree.
python tools/build_remaining_assets.py \
  --base-assets /data2/skylar/custom-benchmark/assets/releases/custom10-v0.1.0/Assets \
  --output-assets /data2/skylar/custom-benchmark/generated/CANDIDATE/Assets
```

## Validation

See `VALIDATION.md` for the measured scope and `asset_release.md` for asset
provenance. Environment checks do not imply a real policy has solved the task.

Run from this directory:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python tools/smoke_runtime_contract.py
python tools/check_xpl_transport.py
```

The last command runs a deterministic policy on a real local WebSocket server,
checking three RGB views, reset, wait, actions and end-of-trial. It makes no LLM
requests. Policy wait responses never advance physics or send duplicate images.

Inside the independently built image, use `tools/assets_validate.py` for USD
dependency checks, and `tools/smoke_tableware.py` for the three-phase physics
check (initial unsolved state, a synthetic correct arrangement, lifted-spoon
rejection). Synthetic fixtures validate the environment and scoring; they are
not evidence that a real policy completed the task.

For each new task, `tools/smoke_remaining_tasks.py` runs the initial state and
task-specific positive/negative sequences in real physics, recording contacts,
stable completion, and all three camera views. For example, inside the candidate
image with the candidate assets mounted at `/assets`:

```bash
python tools/smoke_remaining_tasks.py --assets-root /assets \
  --task restore_compartment_positions --seed 0 --layout 0 \
  --output /validation/restore_compartment_positions
```

`--case NAME` is a debugging filter and marks the report as partial. Acceptance
requires a finished report, all selected cases present and passed, all checks
passed, and no runtime or cleanup error; a progress report is insufficient.
The full release gate also checks every task, unfiltered case coverage, and
matching code/assets/report hashes. Final acceptance reports are indexed in
`validation/additional_tasks_20261208.json`; see `VALIDATION.md` for activation receipts.

## Running one trial

`python -m custom_benchmark.services.worker request.json` accepts a task, seed,
layout, asset root, output directory and either a console policy session or an
XPolicyLab WebSocket endpoint. Credentials are supplied only through environment
variables. A `probe: true` request uses a non-billable no-action policy.

Each result includes benchmark/version, action count, success, score and reason.
Artifacts include `actions.json`, `diagnostics.json`, `lifecycle.jsonl`, three-view
frame manifests and videos where encoding is available. Runtime errors and policy
completion without environment success remain distinct.

Console changes are maintained in the control-plane project. The console reads
the benchmark manifest; it does not import Isaac or task Python source. Deployment
does not create evaluation batches or choose/run a real policy automatically.

## One-node runtime router

`python -m custom_benchmark.services.router` serves the existing sim_node runtime
API on loopback port `25620`. It connects the legacy runtime on `25600` and this
benchmark's runtime on `25610`. See `deploy/router.env.example`. The router never
registers a node or a GPU pool: the existing sim_node remains the only physical
GPU owner. There are two explicit router modes:

- `CUSTOM_BENCHMARK_ROUTER_MODE=fixed` is the default and the current deployed
  mode: GPU 3 has one custom workstation, and the other GPUs serve RoboDojo.
- `CUSTOM_BENCHMARK_ROUTER_MODE=shared`, with matching
  `CUSTOM_BENCHMARK_GPUS=0,1,2,3` on the router and custom runtime, enables the
  local multi-GPU implementation. Capacity comes from the existing console.
  The scheduler chooses a compatible free workstation, and the router switches
  GPU ownership only after the previous backend confirms release. This mode
  still uses one existing node and one registration per physical GPU.

The new shared mode is not activated by copying these examples or editing local
code. Its release must include the matching scheduler, node agent, router,
runtime and release-confirming legacy runtime. See
[`SHARED_SCHEDULING.md`](SHARED_SCHEDULING.md) for configuration and limits.

The following handoff instructions describe the existing **fixed** deployment.

The following are the deployment and handoff requirements. The baseline handoff
has already occurred; applying a new task/asset release still requires completed
acceptance, an idle custom workstation, and matching console/runtime manifests:

1. Upgrade and reload the 211 web, scheduler, and policy-access services with the
   benchmark-aware control-plane code and the same manifest. Model/SAM3 processes
   need no restart for registration. Existing service-owner permissions apply.
2. Confirm the legacy GPU 3 is idle, including pending/unresolved executions.
   Set the existing node's GPU 3 override explicitly to **1**, or **0** to disable
   custom work. The router rejects a missing override or effective capacity >1;
   it never silently reports a different capacity to the host agent.
3. Enable the independent runtime (`CUSTOM_BENCHMARK_ENABLED=1`) and router
   (`CUSTOM_BENCHMARK_ROUTER_ENABLED=1`) with the **same existing node ID**. Point
   that node's existing sim_node runtime URL at loopback `25620` and supply its
   router token. Do not start another sim_node or register another GPU pool.
4. The first capacity command refuses to proceed if legacy GPU 3 is occupied.
   When idle, it sends capacity zero for GPU 3 to the legacy runtime, keeping all
   other capacities. Custom admission remains closed until status confirms zero
   old stations, the old GPU 3 process stopped/absent, and no warm worker. Check
   `handoff_ready: true` before manually creating a test batch.

Starting the router by itself changes no backend state. Default disabled mode is
legacy passthrough. While enabled, `start_execution` must match benchmark version
and workstation GPU; legacy starts on the custom GPU are rejected. Stop and
reconciliation requests route by namespace, preserving execution IDs. Event IDs
have deterministic backend prefixes, so identical backend IDs cannot collide and
acknowledgements still reach the right journal after a router restart.

Capacity zero closes admission; an already running custom execution remains
visible as draining until released. It does not terminate a trial implicitly.
Rollback likewise requires both custom execution cleanup and restoring the
legacy GPU capacity; merely hiding the new service is not a safe handoff.

No-GPU validation: `PYTHONPATH=src python -m unittest discover -s tests -v`.
Router/runtime tests use fake runtime backends, not a real policy or evidence
of physical GPU switching on the live host.

Service templates are in `deploy/custom-benchmark-{runtime,router}.service.example`.
Copying these templates does not install or enable services. Both use the existing
code path `/data3/CustomBenchmark`, independent data/config files below
`/data2/skylar/custom-benchmark`, and the inspected host control interpreter
`/usr/bin/python3.11` (3.11.14). These HTTP services use the standard library;
Isaac remains inside the independent image. Host 63's `/usr/bin/python3` is 3.10
and must not be substituted for that explicit interpreter.
The service account must already have authorized access to the configured Docker
socket; the templates do not grant privileges or alter Docker permissions.

Cold starts are admitted separately from workstation capacity. Each custom runtime
process defaults to at most two initializing workers across the node and one per
GPU (`CUSTOM_BENCHMARK_STARTUP_CONCURRENCY=2`,
`CUSTOM_BENCHMARK_STARTUP_PER_GPU=1`). A worker releases its startup permit at
`scene_ready`; ready workers continue running concurrently. Queued starts remain
in the preparing state and can be cancelled without launching a container. Their
queue/startup timings are recorded in the run directory's `startup.json`.

Camera warmup allows 600 seconds by default
(`CUSTOM_BENCHMARK_CAMERA_STARTUP_TIMEOUT_S`), while the host Docker supervisor
allows 900 seconds from container launch to `scene_ready`
(`CUSTOM_BENCHMARK_WORKER_STARTUP_TIMEOUT_S`). Queue time is excluded. The latter
can terminate a native render that never returns; it must exceed the camera
budget and remain below the 4200-second total worker watchdog. Fresh dispatcher
deliveries, complete RGB buffers, and stable exposure are still required.
Failed cleanup quarantines an unreleased startup permit until the process is
reconciled and the idle runtime is restarted. Run one custom runtime process per
node; multiple independent processes do not share this in-memory admission gate.

The local deployment guide identifies the existing host agent as
`robodojo-sim63-node.service`, with checkout `/data3/RoboDojoGo/sim_node` and
environment file `/data3/RoboDojoGo/sim_node/.env`. Its owner must confirm the live
unit's `WorkingDirectory`, `ExecStart`, and `EnvironmentFile` read-only before
applying those names. Back up the file and record its original runtime URL/token.
Change only these two entries for the routing cutover:

```dotenv
SIM_NODE_RUNTIME_URL=http://127.0.0.1:25620
SIM_NODE_RUNTIME_TOKEN=<same private value as CUSTOM_BENCHMARK_ROUTER_TOKEN>
```

Keep `SIM_NODE_ID`, GPU indices, journal/state path, scheduler URL/token, and
tunnels unchanged. Restart only the identified existing agent service after the
211 upgrade and idle-GPU checks; never launch a parallel agent. The known old
runtime service is `robodojo-sim63-runtime.service` and remains running for the
other GPUs. Confirm one node and one physical GPU UUID per existing pool in the
control plane before creating any trial manually.

Rollback: set custom GPU capacity to zero, wait for active custom executions and
containers to be released, then stop the router/custom services. Restore the
backed-up agent URL/token and its original GPU 3 capacity, and restart that same
agent. Its next capacity synchronization re-enables the old runtime's GPU 3.
Keep both runtime journals, results and assets; no database deletion or resetting
execution identities is part of rollback. If cleanup is unresolved, leave GPU 3
disabled and reconcile it before restoring legacy admission.

Preparation may copy code and verify hashes without activating a candidate.
Do not repeat the baseline handoff or redirect the live node simply because a
new asset directory exists. Record the candidate image ID, code and manifest
hashes, final validation reports, and service reload verification before marking
this expansion deployed. The existing 63 agent needs the benchmark-aware
`sim_node/agent.py` and new `core/benchmark_registry.py` under its actual existing
Python import root before activation; capability matching itself is standard
library code and does not require a manifest or a new GPU pool.
