# Validation record — 2026-12-08

## Nine-task expansion accepted

The final independent asset release is `custom10-alltasks-20261208T081340Z`
under `/data2/skylar/custom-benchmark/assets/releases/` on host 63.
All nine new tasks passed complete real-Isaac physical fixture checks; the
manifest enables all ten tasks. This is environment acceptance, not autonomous
policy success. This validation ran zero policies, made zero LLM requests and
created no console evaluation batch. The user has separately run task 9.

## Physical coverage

Each new task was validated at **seed 0 / layout 0** with an initial unsolved
scene, full positive/negative cases, actual physics contacts, release/stability
and three RGB views. Memory tasks also verify preview acknowledgment, hidden
instructions/card or shuffled scene, and no private goals in observations.
Fixture poses are synthetic; contacts, velocities and success are measured.

| No. | Task | Checks passed | Complete cases |
| --- | --- | --- | --- |
| 1 | `match_containers_and_lids` | 8/8 | 3 |
| 2 | `retrieve_from_storage_rack` | 8/8 | 3 |
| 3 | `restore_compartment_positions` | 15/15 | 3 |
| 4 | `remembered_order_sorting` | 17/17 | 4 |
| 5 | `insert_slider_into_rail` | 6/6 | 2 |
| 6 | `connect_plates_with_pin` | 8/8 | 3 |
| 7 | `assemble_two_level_shelf` | 8/8 | 3 |
| 8 | `partition_pack_close_box` | 12/12 | 5 |
| 10 | `sort_by_comparative_conditions` | 10/10 | 4 |

Total: **92 physical checks**.

Exact report paths and SHA256 values are recorded in
[`validation/additional_tasks_20261208.json`](validation/additional_tasks_20261208.json)
and each task's `manifest.json` entry. Acceptance also requires a finished
report, every expected case exactly once, all checks true, no cleanup errors,
and a successful container exit. Partial or unfinished older attempts are not
release evidence.

All **81 new layouts** have offline generation, geometry and scoring checks.
Only one layout per task has physical fixture coverage; no policy success rate
or all-layout physical success claim follows from this release.

## Corrections verified during acceptance

- Compound collision geometry preserves cavities and holes, without activating
  the combined visual hull as an extra solid collider. Existing task 9 keeps
  its original collision-loading path.
- The shelf cap cavity is 20 mm deep: its roof rests on the post while its lower
  rim has 2 mm clearance from the panel. This removes competing coplanar
  contacts; scoring and velocity tolerances were not relaxed.
- The shelf alone uses PGS with 64 minimum position and 4 velocity solver
  iterations. The TGS comparison retained periodic cap angular-velocity noise;
  PGS produced a continuously stable assembly. PhysX stabilization stays disabled.
  The external-forces-every-iteration flag is retained in the tested configuration
  but is ignored by PGS; it is not credited with the PGS improvement.
  Timestep, mass, gravity, friction and success
  thresholds are unchanged. Its report records the resolved and actual USD
  scene parameters; the other nine tasks retain their existing configuration.
  Robot joint tracking/contact response under PGS has not been performance-qualified
  by these synthetic fixtures; real policy runs remain a separate validation.
- Comparative-sorting validation places tall objects 4 cm farther back within
  the target tray, clear of the parked fixture robot. Incorrect/moving/tilted
  deliveries still fail unchanged thresholds.
- Memory preview acknowledgment discards the preview action chunk. Visual-only
  preview props are explicitly hidden in USD. After teleporting objects, the
  runtime requests a one-shot DLSS history reset with
  `/rtx-transient/post/dlss/forceParamReset` and waits for eight delivered frames
  before capture. The installed multi-camera renderer retained ghosts with
  a context-level accumulation reset or 32 renders alone; the direct DLSS
  reset removed them without changing DLAA, denoising or physics. Normal action captures
  retain their existing cadence. Physical state, visibility and task-specific
  RGB region checks replace the old insufficient image-hash comparison. Only
  the rerun memory reports with all three new checks count as acceptance.
  Execution begins only after fresh images and the execution instruction are supplied.
- Identical packing dividers may exchange slots, with a one-to-one assignment.

## Integrity and local tests

- 133 standalone regression tests and 8 targeted console registration/dispatch
  tests passed. These are separate from physical validation.
- Runtime snapshot verification covers 58 vendored and 36 authored files (94).
- 3,297 asset files include 576 generated objects and 96 layouts (81 new + 15
  existing). All 1,176 USD roots passed dependency closure.
- All 255 original baseline files are byte-preserved. The final shelf revision
  changes 153 files belonging only to task 7; the other 3,144 files are identical
  to the earlier candidate. Earlier complete reports for unchanged tasks remain
  applicable. Task 7 is tested again against the revised assets.
- Final asset manifest SHA256:
  `36687d2efe933df5f7fc6bba985a2b0f2ade62dbb9e1d8157926fa3f3309bb06`.
- Readiness verifies every ready task/seed/layout and each referenced USD,
  metadata and description. Only the original task-9 plate/cup may omit their
  optional descriptions; if present, those descriptions must also be hashed.

## Deployment records

The existing independent route uses one custom workstation on GPU 3 of host 63.
The expansion does not create another node/pool, alter GPU 0/1/2 capacities, or
restart the legacy runtime or node agent. The console consumes the task manifest
from `/data4/robodojo/GCWM-RoboDojo/CustomBenchmark/manifest.json` on host 211.

Actual activation, pinned image ID, source hashes, backups and service checks
are written to `/data2/skylar/custom-benchmark/deploy_staging/release-*/release.json`
and `publish.json`; `deploy_staging/final_release.json` identifies the selected
release directory. Asset generation alone is not proof of activation. User
evaluation batches and policy selection remain manual.

## Task 9: historical independent physics evidence

The earlier independent task-9 smoke on host 63 mounted only the benchmark's
asset release, private extension snapshot, private cache and validation output.
It did not mount the original RoboDojo checkout or asset root. That historical
run used GPU 1 after idle checks; the live custom runtime now uses GPU 3 with
one workstation. The older GPU-1 probe is not a deployment allocation.

`/data2/skylar/custom-benchmark/validation/smoke_20261208_032742/output/report.json`
records **14/14** checks for seed 0, layout 0:

- Initial layout unsolved, with the four objects supported by the tabletop.
- A synthetic correct arrangement satisfies placement, release and physical
  stability without changing scoring thresholds.
- A lifted spoon fails the contact requirement.
- All three phases supply three RGB views; capture does not advance physics.

Those checks used no policy or LLM. They describe that specific smoke run, not
the complete execution history: subsequent user-launched task-9 policy runs
exist. The remaining 14 layouts have offline checks rather than this physical
fixture coverage. The standalone generator reproduced 13 task-9 layouts
byte-for-byte on Linux; two differ only in three quaternion float values, with
maximum absolute difference `1.1102230246251565e-16`. The release preserves the
original layouts. Task 9 still uses fixed spatial instructions in version 0.1.0;
varying the language constraints remains outside this implemented scope.

## Transport and control plane

The earlier real XPolicyLab WebSocket client/server check passed reset, three
RGB views, wait, action, completion and trial-end handling with a deterministic
stub and zero LLM requests. The copied robot config reports `arm_dim=[6,6]`,
`ee_dim=[1,1]`. Wait responses do not advance physics or duplicate observations.

Local tests cover scoring, sequence rules, wait/action boundaries, namespace
matching, command idempotency, session cleanup, retryable result upload,
recovery, GPU handoff and event acknowledgements. Console tests cover
benchmark-aware selection, dispatch, live progress and result separation.
Offline tests and transport checks are distinct from live policy execution.

