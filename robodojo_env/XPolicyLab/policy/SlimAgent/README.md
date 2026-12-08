# SlimAgent

**Idea:** [Code as Agent Harness](https://arxiv.org/abs/2605.18747) — code is the executable, inspectable, stateful medium for agent reasoning, acting, and environment modeling.

SlimAgent is an evaluation-only RoboDojo Agent Track policy. It bundles a private snapshot of the robot API / Bridge / SAM3 runtime originally shared with `policy/robodojo`, and materializes a **Plan–Execute–Verify harness as episode-local workspace code** before the first model turn.

## What is different from `robodojo`

| | `robodojo` | `SlimAgent` |
| --- | --- | --- |
| Planning | Mostly natural-language plan text in replies | Executable `harness.Plan` → `harness/plan.json` |
| Memory | Implicit in the chat transcript | Episode-local `harness.Memory` → `harness/memory.json` |
| Verification | Ad-hoc visual checks in text | Append-only `harness.Verify` → `harness/verify.jsonl` |
| Acting | Raw `robo.move_to` / `set_gripper` | Embodied `primitives` skills on top of `robo` |
| Prompt | Full robot contract, API reference and knowledge | Compact core, API/skill indexes and task card; detailed guides load on demand |

Harness / primitives artifacts are seeded into each episode workspace and discarded after the episode. They are task-agnostic scaffolding, not precomputed task recipes (Agent Track §2 / §4).

## Layout

```text
SlimAgent/
├── model.py                     # XPolicyLab Model → Bridge → play_episode
├── play.py                      # Episode driver (seeds harness, then LLM loop)
├── harness.py                   # Harness/primitives contracts + workspace seeding
├── workspace_seed/primitives/   # Embodied skill package copied into each episode
├── runtime/                     # Private robot, model, prompt, motion and perception runtime
├── deploy.py                    # Client eval loop (wait / empty finish)
├── deploy.yml / manifest.json / launch.json
└── *.sh                         # install / eval / server / client
```

The runtime imports as `XPolicyLab.policy.SlimAgent.runtime`, including its
knowledge files and dynamically loaded robot adapter. It does not install, alias,
or replace the top-level `robodojo` package. Other policies continue using their
existing shared `src/robodojo` or installed dependency. Changes to that shared source
do not automatically update this bundled snapshot; port and test relevant changes
inside `runtime/` when updating SlimAgent.

Result directories use the console's shared layout helper when installed; on an
official XPolicyLab checkout without that extension, the package creates unique
opaque episode directories under the configured result root.

## Progressive disclosure

The initial prompt contains one compact execution contract, a generated Robot API
index, a skill catalogue, the task card, and concise Harness/Primitives instructions.
It does not include the full operating-knowledge file or every API/result docstring.
Critical evidence, gripper, staged-motion, observer-arm and final-state rules remain
visible throughout the conversation. Routine summaries report the current or changed
milestones; the complete structured plan stays available in `harness/plan.json`.

Before the first use of an operation, the agent calls the read-only tool
`read_skill(names=["grasp"])` with exactly one current-stage name from the catalogue.
The default `detail="compact"` returns the operating guide and concise API details,
together with document identifiers/version information. The loader accepts registered skill
names, not arbitrary filesystem paths. It does not move the robot, produce camera
images, or consume the Python-call budget. Reading still takes wall time and model
requests. Do not preload later stages; at most one guide call is accepted per reply.
Use `detail="full"` only to resolve a specific missing API detail.
The registered guides are `perception`, `grasp`, `transport`, `insertion`,
`handoff`, and `recovery`. The agent must receive the guide before submitting
dependent Python actions, rather than reading and acting in the same tool round.

Within a conversation, the first successful load supplies the text; a repeated read
of the same version returns a short reference. API methods, result structures and
primitive signatures shared by different guides are disclosed once per detail level.
Context compaction resets this delivery state so an evicted guide can be read again.
Guide text is never silently cut and represented as fully delivered.

### Bounded dialogue and stable visual suffix

The model receives at most `context_max_chars: 48000` serialized characters of
dialogue text, including its immutable task/core prompt. This is a character budget,
not an exact token limit; image tokens, image-source labels and tool schemas are
separate. Ordinary tool output has a `tool_result_max_chars: 3200` soft limit that
preserves errors, pending verification and action/observation boundaries. Full JSON
results remain readable in the episode workspace's `context_history/` directory.

When the text reaches the high watermark, a deterministic checkpoint replaces old
complete assistant/tool groups. It records the current Harness plan/memory/ledger
and recent omitted outcomes, then retains up to `context_keep_rounds: 8` recent
complete groups. The checkpoint stays frozen as new turns append, until the next
compaction. It never establishes physical success or holding; current observations
remain necessary. Python variables and Harness files survive compaction. No extra
model request is used to summarize history.

The latest complete assistant/tool group is retained even above the compaction
target. If it cannot fit the hard limit with the core prompt and a minimal
checkpoint, the episode stops with a context-budget error and an archive reference
instead of continuing with missing action feedback.

Surviving milestone head images and the latest observation batch move together
with their source labels to the final user message in each model request. The
existing image retention/cap rules still apply, and required post-action images
remain mandatory. Retiring old images no longer edits the earlier dialogue text.
This improves prefix stability but does not guarantee provider cache hits.

`generation.context_profile`, `generation.compactions` and each request manifest
record the projected text size and compression boundary. Original tool events,
Python cells, images and full request/response archives remain available for audit.

The compact rules distinguish a small, clear verification lift from full transport:
after a visually plausible close, such a lift may test whether the target follows,
with grip/orientation preserved and inspection before further motion. Full transport
still requires confirmed holding. Home/release choices follow the task's required
final state rather than an unconditional cleanup sequence.

## Embodied primitives

Initialize the episode objects in the first Python cell, before motion:

```python
import harness, primitives
plan, memory, verify = harness.Plan(), harness.Memory(), harness.Verify()
plan.add_milestone("grasp", target="the red cube held", evidence="object follows fingers")
sk = primitives.bind(robo)
```

Load the relevant guide through `read_skill`, then perform approach and descent
in separate calls, inspecting each result. A later closing cell can record progress:

```python
grip = sk.close("right")  # approach/alignment were inspected in earlier calls
progress = verify.check_result("grasp", grip)
plan.mark("grasp", progress["plan_status"], note=progress["evidence"])
print(grip.status, grip.evidence, grip.error)
# Stop here and inspect before choosing the next action.
```

Each call returns `Result` with `ok`, `status`, `action_ok`, `evidence`, `data`, and
`error`. `verify.check_result(...)` records primitive progress; a passed command
does not confirm an entire milestone. Use `verify.check(ok=True/False, ...)` only
for an explicit evidence-based milestone verdict.
`approach_top` / `descend_grasp` accept a `find` Result, a locate object, or `[x,y,z]`.
`place_on` needs a support with both `center_xyz` and `top_z`, directly or in a `find` Result.
Low-level `robo.*` remains available for unusual motions.

After an IK refusal, use `sk.check_reachability("right", candidates)` (or the
read-only `robo.check_reachability`) to compare at most eight explicit candidate
poses in one Python call. It reuses strict IK, Cartesian-path and table guards;
it does not move, select a substitute, or check scene/held-object collisions.
The selected later action still runs its full checks. Repeating the same zero-step
IK failure through `sk.goto` at the same complete measured joint/gripper state
returns `repeated_unreachable_target`; changed states and partial/tracking failures
are checked anew.

### Decision boundaries and pushes

The OpenAI agent loop permits one state-changing robot API per model reply,
shared across every Python tool call in that reply. The check runs before the
backend; a second action reports `observation_required` even if generated code
catches the exception. Read-only calls and Harness updates remain available.
The next decision can act after current camera evidence was returned to the model;
missing camera evidence keeps the action lock and read-only Python can retry capture.
Disabling normal image returns does not disable this evidence requirement. A refusal
is a pending decision boundary, not a physical failure. One `move_to` can still
contain many control steps; `home` remains a composite API requiring visual clearance.

`push_along` now requires `stage="approach"`, `"prepare"`, or `"push"`; a call
without a stage is rejected before movement. Each stage performs at most one robot
API and returns for observation: approach moves to the start with an open gripper,
prepare closes it, and push follows a Cartesian line while preserving the prepared
orientation/gripper command. Reuse the same bound `sk` and route arguments.
Unprepared stages and changed start/orientation/grip are rejected without implicit
corrective motion. Completed stages remain `needs_verification`; end-point arrival
does not certify object displacement. Inspect failures before starting a new approach.

### Geometry measurement quality

`find` keeps its existing localization meaning (`found` with a 3D coordinate).
Its compact `data["object"]` now also exposes `views`, `geometry_quality` and
measurement `source`; `data["needs_observation"]` distinguishes an available
coordinate from an adequately supported height estimate. Missing legacy quality
is unknown, not reliable. Segmentation `score` and geometric projection `match`
are separate quantities, neither a calibrated metric error bound.

The quality/source metadata distinguishes fresh multiview, rough/single-view,
cached and unavailable measurements, and lists actual contributing cameras and
observation steps. Height-cache reuse requires matching primary image, mask and
camera pose, rather than the query text alone; reused heights retain their original
source. `height_usable` only gates the current table-supported estimate. It does
not certify scene clearance, reliable dimensions of a held object, or benchmark
success. Complete SAM3 traces remain archived instead of being injected into the
image-history annotations. Active observation-arm planning and scene collision
planning are separate work; these changes supply quality metadata and boundaries.

SlimAgent configures its native toolkit per episode with
`gripper_feedback_source="command_target"`: official XPolicyLab gripper observations
contain control targets, not measured finger openings. Raw gripper results expose
`feedback_source="command_target"`, `holding=None`, `grasp_status="unknown"`, and
`width_m=None`. Zero must not be interpreted as an empty grasp. A completed
`close`/`open` returns `action_ok=True`, `ok=False`, `status="needs_verification"`,
and no error; the readonly `holding` check has the same pending status without
claiming an action was executed. `require()` blocks pending results.

Pending checks keep the plan `in_progress`, do not create a failed milestone image,
and do not trigger any automatic open. Confirm using current permitted observations;
SAM3 localization alone is not proof of contact or a stable hold. Snapshots and ledger
entries label their gripper feedback source. Other strategies retain their existing
runtime and behavior. The client, observation payloads, action format, and simulator
are unchanged. Deploy the complete policy directory, including `runtime/`. Startup
checks the bundled runtime's feedback-source support before constructing the robot.

### Staged transport

`lift` moves vertically on a Cartesian line and preserves pitch, yaw, roll and
the last gripper command. `place_at` / `place_on` execute **one stage per call**:
`raise` (default), `translate`, then `descend`. Inspect current images and the
result between calls; pass the same target and returned `data["transit_z"]` to
the next stage. Translation requires sufficient height, descent requires XY
alignment, and a partial or failed motion does not advance the stage. Neither
primitive opens the gripper. A completed stage is `needs_verification` with
`action_ok=True`; it does not confirm physical placement or a milestone.

Transport preserves the current orientation. Explicit placement angles that
would rotate it are rejected; use a separate `goto` in inspected free space.
For `place_at`, the default transit height is
`max(current_z, target_z + clearance)`. For `place_on`, the target height is
`support.top_z + clearance` and the transit minimum adds `approach_clearance`.
These heights are not an obstacle map. Choose a larger `transit_z` when live
geometry requires it, within the robot's reach. The target describes the grasp
point; include the held object's bottom offset in `place_on`'s `clearance`, or
choose the grasp-point target directly with `place_at`.

Slim also calls `configure_motion_safety(enabled=True)` before constructing its
robot. In this per-instance mode `path="auto"` refuses a failed Cartesian line
instead of silently falling back to a joint swing. Unreachable targets are
rejected instead of substituting a nearby position or orientation; automatic
half-turns for interchangeable open fingers are disabled too. Each waypoint is checked
against joint-state feedback and FK; bounded settling tolerates lag, while
persistent error stops the remaining path and reports the tracking reason.
This is a tracking guard, not a collision sensor. Explicit joint paths and
`home` still require visual clearance. Table checks do not model scene objects,
carried geometry or full arm-to-arm collision volumes.

Other policies retain their existing runtime. Deployment must include
the complete policy directory; startup rejects a bundled runtime lacking the
motion configuration method. No simulator or client change is required.

## Installation

Inside the policy environment (CUDA `torch` + matching `torchvision` already present):

```bash
cd XPolicyLab/policy/SlimAgent
bash install.sh              # XPolicyLab server dependencies + sam3; runtime is bundled
bash download_assets.sh      # optional local SAM3 weights
```

Keep this directory inside an XPolicyLab checkout. `install.sh` installs the
framework dependencies and verifies the bundled runtime from that checkout;
it does not require an outer `src/robodojo`, a `ROBODOJO_SOURCE` setting, or a
separate installation of the `robodojo` package. The server adds only the benchmark
and XPolicyLab roots to its import path, alongside any caller-provided paths.

Eval still requires the shared SAM3 service (`ROBODOJO_SAM3_API_URL`), same as
before, plus the configured model API. Bundling the runtime does not bundle or
start those services, and does not replace official-environment evaluation checks.

## Evaluation

```bash
export OPENAI_BASE_URL=https://YOUR_API_HOST/v1
export OPENAI_API_KEY=...
export ROBODOJO_MODEL=gpt-6-astra

cd XPolicyLab/policy/SlimAgent
bash eval.sh RoboDojo stack_blocks no-checkpoint arx_x5 joint 0 0 0 <policy_env> <sim_env>

# Offline wiring check (no simulator, no model call)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls no-checkpoint arx_x5 joint 0 0 0 <policy_env> <sim_env>
```

`action_type` must be `joint`; `env_cfg_type` is `arx_x5`; `ckpt_name` is ignored (`no-checkpoint`). Batch eval is not supported.

## Harness loop (what the model is told)

1. **Plan** — first `python` cell: `import harness`; set goal and milestones with observable evidence.
2. **Execute** — bounded action phase for the current milestone only.
3. **Verify** — log progress via `verify.check_result(...)`; confirm milestone evidence with
   `verify.check(...)`, then `plan.mark(...)`. Pending results are not failures.
4. **Finish** — when the final milestone is evidence-confirmed, or when stuck after recovery.

Episode outputs under `result_dir` include `harness_final/` and `harness_snapshot.json` for inspection.

## Configuration

Same keys as `policy/robodojo/deploy.yml` (`robot`, `model`, `max_turns`, `budget_s`, `images`, `feedback`, `openai_options`, `poll_s`, `wrap_up_s`, `result_dir`). Environment variables: `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `ROBODOJO_MODEL` (or `ROBODOJO_*` aliases used by the server script).

The default history options are:

```yaml
openai_options:
  max_context_images: 40
  history_image_cameras: [cam_head]
  history_milestones_only: true
  context_max_chars: 48000
  context_keep_rounds: 8
  tool_result_max_chars: 3200
```

Historical imagery keeps only the latest head-camera checkpoint for each confirmed,
failed or blocked milestone. `verify.check(...)` captures a checkpoint synchronously;
`plan.mark(...)` also captures one for `confirmed`, `failed` or `blocked`. Capture occurs
at that call's exact recorded primitive step, even when a cell checks multiple milestones
and then moves again. `in_progress` marks do not replace completed or failed evidence.
These statuses are the policy's self-checks, not the simulator's success verdict.
Set `plan.set_next(name)` before switching goals so SAM3 calls made before motion
can remain associated with that milestone as earlier evidence.

The latest image batch still includes all available views and explicit displays. When
new images arrive, ordinary intermediate head images, initial scene images without a
milestone, and old wrist/display images leave context. A text-only turn or retried
request does not age the current batch. Each retained checkpoint carries adjacent JSON
with its milestone target, status, evidence, original image source, `sam3_status`
and `sam3_count`. Detailed `sam3_detections` records are omitted from model messages
for both new and historical checkpoints. The count describes recorded calls,
including misses; it is not a successful-detection count. Rechecking a milestone
replaces its old image and adjacent metadata together.
The 40-image total includes the latest batch; oldest images are removed above that cap.
The runtime enforces retention, replacement and eviction in code. These mechanics are
not appended to the model prompt; the prompt only distinguishes historical evidence
from current observations. Per-image milestone metadata and lightweight SAM3
recording status remain attached. SAM3 calls and their normal tool results are unchanged.

SAM3 tracing records actual calls without adding detections. Records include the prompt
or point, source camera/primitive step/RGB fingerprint, found/score/box/centroid/area,
input-image and mask references, and errors or misses. A matching camera, step and image
is labelled `same_image`; other cameras at the same primitive step are labelled
`same_native_step_other_camera` (the primitive step is not a unique observation ID);
older results attributed to the milestone are labelled `earlier_evidence`.
No recorded call is reported as `not_run`; unrelated calls as `no_matching_evidence`.
Cached geometric estimates and policy-written coordinates are not relabelled as fresh
SAM3 detections. Source fingerprints refer to original RGB pixels, before any optional
`image_max_side` resizing for model requests.

Full SAM3 records remain in checkpoint and image manifests on disk; only the
model-facing annotation is reduced. All images and evidence remain on disk after
context eviction: `milestones/checks.jsonl`
and per-checkpoint JSON/PNG, `perception/records.jsonl` and SAM input/mask PNGs,
`image_manifest.jsonl` linking each model image to its checkpoint, and each actual request
under `model_io/`. The policy can reread `harness/checkpoints.jsonl` in its workspace.
Set `history_milestones_only: false` to retain all historical head views; omit both
history options to keep the shared runtime's original all-camera history behavior.

## Tests

Offline (no simulator / no LLM):

```bash
# from the repo root
python -m pytest tests/test_slimagent_context_budget.py tests/test_slimagent_context_integration.py tests/test_slimagent_skills.py tests/test_slimagent_reachability.py -q
python -m pytest tests/test_command_gripper_feedback.py tests/test_slim_gripper_feedback.py tests/test_milestone_capture.py tests/test_slim_harness_ledger.py -q
python -m pytest tests/test_motion_safety.py tests/test_slim_transport.py tests/test_robodojo_motion.py -q
```
