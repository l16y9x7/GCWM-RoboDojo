# GCWM_15

This version derives from `GCWM_copy`. Copy this directory to
`XPolicyLab/policy/GCWM_15/`. RoboDojo imports `GCWM_15.deploy` and the
policy server imports `GCWM_15.model` under `XPolicyLab.policy`.
Standalone runs write to a fresh `episode-*` directory under `result_dir`.
The team console uses its batch and episode labels for the same logs.

### Optional official demonstrations

When available, the first request includes the live opening followed by a
labelled head-camera grid from public example 1. The agent can inspect details
before registering milestones. The task card says whether the grid is attached,
unavailable or unchecked. A single image slot prioritizes the live opening.
In that case, request the grid on demand with `robo.demo()`.
Up to 16 frames span the clip evenly, including
both endpoints. Each tile shows its frame number and both measured openings.
The footer estimates opening and closing events from the full recording.
It marks the first frame of each change of at least 0.15 over six frames.
These observations alone cannot establish contact.

Take frame numbers from the grid or its gripper events. Pass the selected numbers
to `robo.demo(frames=selected_frames)`, or request an interval with
`robo.demo(start=first, end=last)`. Each frame shows the head and both wrists. Ranges
include both endpoints and default to six frames. Detail requests accept
up to eight frames. Frame numbers start at zero. Set `example=2` on both
calls to inspect another example. Missing data leaves the policy free to proceed.

On the policy host, set `GCWM_DEMO_DATA` (or `demo_directory` in deploy.yml)
to the prepared LeRobot v3 video directory. Keep `data/`, `meta/`, `videos/`,
`task_index.json` (public task names to dataset indices) and `source-manifest.json`
together. The reader checks the declared RoboDojo release against
`118aedd788d902d9a4e4de5f3053ebb98ce1aead`. A raw video download alone lacks
the two local metadata files. Install FFmpeg on PATH and PyArrow in the policy
interpreter or set `GCWM_DEMO_PYTHON` to a separate interpreter with PyArrow.
The console launch profile uses the existing prepared copy on the policy host.
The console task name selects the collection only. Example selection is independent
of the evaluation layout and seed. Standalone runs use the configured task name.

### Observations

The opening observation, last action and milestone checkpoints each use a
labeled JPEG. The head view is 640×480 and each wrist is 320×240. Failed
motions can add a chronological sheet of up to six smaller three-view frames.
During a milestone, new views are appended. A completed checkpoint clears earlier
action previews while retaining the opening view, the latest checkpoint for each
milestone and the current tool reply. To preserve the cached prefix near the end
of a multi-stage plan, cleanup is deferred while at most two stages and at most
one third of the plan remain, provided the images fit. The hard cap still applies.
A checkpoint identical to the opening view
at step zero refers back to it. Original camera PNGs and
geometry remain in native coordinates. The full archive is available for human
debugging. The policy can retrieve only the original views included in successful
model requests, even after those views leave context. Missing panels are labeled.
Frame numbers can have gaps.

The RGB adapter exposes `project`, `intersect_plane`, `triangulate` and
`check_projection` on original camera coordinates. Match wrist measurements
to their action endpoint. `preview_both` runs the same kinematic checks as
`move_both` without advancing the simulator. Register measured world boxes
with `protect` and carried boxes in the TCP frame with `payload`. Both persist
within the episode. Inspect `scene()`, update shifted objects and clear the
load after release. The checks approximate geometry and assume a rigid grasp.

```python
robo.show("cam_left_wrist")                      # Latest original
robo.show("cam_head", step=0)                    # Opening frame
robo.show("cam_right_wrist", step=3, sim_step=2) # Only if this wrist was shown
```

**Contributor:** GCWM | **Paper:** GCWM technical report | **arXiv:** not yet available | **Original code:** [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) (Apache-2.0; see [`GCWM/NOTICE`](GCWM/NOTICE))

`GCWM_15` is this XPolicyLab adapter, a separate experiment copy of `policy/GCWM`. The package — the episode loop, the `robo` API, and the prompts — is included as [`GCWM/`](GCWM/) (`src` layout; imported as `GCWM`). The policy server puts this copy's `GCWM/src` first on `PYTHONPATH`, so it does not load the original adapter. It runs a code-writing agent on RoboDojo: a language model writes Python against a small robot API (`robo`), one cell at a time, while the episode runs; each motion call becomes native joint actions. The same program-writing loop, the same primitives and the same prompt serve every task: nothing is tuned, routed or stored per task. There is no VLA and no training entry; SAM3 (segmentation) is the only model the policy side loads. The adapter is evaluation-only and supports `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Inside the policy environment (any environment with a CUDA build of `torch` and the `torchvision` built for it; `install.sh` installs neither and keeps both as they are):

```bash
cd XPolicyLab/policy/GCWM_15
bash install.sh              # XPolicyLab's server, the GCWM package, the sam3 package
bash download_assets.sh      # SAM3's checkpoint (3.4 GB) into ./checkpoints/sam3.pt
```

`install.sh` installs the package from `GCWM/` next to this script (`pip install -e`), then XPolicyLab. Pass another checkout, or set `GCWM_SOURCE`, to use that instead. `download_assets.sh modelscope` fetches the checkpoint from the ModelScope mirror; `SAM3_CHECKPOINT_PATH` names a checkpoint kept elsewhere. The simulator's environment needs nothing beyond RoboDojo's own installation.

## Data Processing

Unsupported: there is no dataset. `process_data.sh` is omitted (evaluation-only adapter).

## Training

Unsupported: nothing is trained and there is no checkpoint directory. `train.sh` is omitted (evaluation-only adapter).

The technical report is scheduled for public release on 2027-03-31. The arXiv link above will be filled in when that report is posted.

## Evaluation

The programs are written by a model behind an OpenAI-compatible chat endpoint:

```bash
export OPENAI_BASE_URL=https://YOUR_API_HOST/v1
export OPENAI_API_KEY=...
export GCWM_MODEL=<model name>         # the model's name at that endpoint

cd XPolicyLab/policy/GCWM_15
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example
bash eval.sh RoboDojo stack_blocks no-checkpoint arx_x5 joint 0 0 0 GCWM RoboDojo

# Offline wiring check (no simulator, no model call)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls no-checkpoint arx_x5 joint 0 0 0 GCWM RoboDojo
```

`action_type` must be `joint`: the program's poses are solved to joint targets by the package's own kinematics. `env_cfg_type` is `arx_x5`. `ckpt_name` is ignored; `no-checkpoint` is the conventional placeholder. Batch evaluation is not supported: one conversation drives one environment (`eval_batch: false`). The policy GPU holds SAM3 (about 8 GB). Each episode's programs, tool calls and transcript are kept under `result_dir` (default `./results`). RoboDojo records layouts and scores in its own `eval_result/`.

`EVAL_ENV_TYPE=debug` holds the robot where the debug client's observation has it: the loop, the action keys and their dimensions are exercised, and no episode is started. A completed debug run prints `[MAIN] eval finished`.

### Split deployment with official RoboDojo

Use one RoboDojo revision and its recorded XPolicyLab submodule on both hosts. Put the full policy directory at `XPolicyLab/policy/GCWM_15` on the policy host. Start the server from the RoboDojo root with the actual task name so it can select the matching official demonstration. The example uses an SSH-forwarded port on the simulator host.

```bash
# Policy host, with the model API configured and the shared SAM3 service running.
bash scripts/robodojo.sh server \
  --policy-dir XPolicyLab/policy/GCWM_15 --policy-env "${POLICY_ENV:?set the policy conda environment}" \
  --task stack_bowls --ckpt no-checkpoint --env-cfg arx_x5 --action-type joint \
  --bind-host 127.0.0.1 --policy-port 50890
```

On the simulator host, put `__init__.py`, `deploy.py` and `deploy.yml` from the same policy revision in one directory. Mount it read-only in the [official simulator image](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/docker/README.md). Point `SIM_IMAGE` at the tag built from your checkout, and set the other variables below to absolute paths. For multiple policy servers, give each server and its client a matching port.

```bash
# Simulator host. Establish the port forward before running the client.
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:50890:127.0.0.1:50890 "${POLICY_SSH_HOST:?set an SSH host alias}"
```

```bash
# Simulator host, in a second shell.
mkdir -p "${EVAL_RESULTS:?set the results directory}"
docker run --rm --gpus all --network host --ipc host \
  -v "${SIM_ASSETS:?set the Assets directory}:/workspace/RoboDojo/Assets:ro" \
  -v "${SIM_ASSETS}:${SIM_ASSETS}:ro" \
  -v "${SIM_CACHE:?set the simulator cache directory}:/root/.cache" \
  -v "${POLICY_ADAPTER:?set the client policy directory}:/workspace/RoboDojo/XPolicyLab/policy/GCWM_15:ro" \
  -v "${EVAL_RESULTS}:/workspace/RoboDojo/eval_result" "${SIM_IMAGE:?set the official image tag}" \
  bash scripts/robodojo.sh client --task stack_bowls --policy-name GCWM_15 \
    --policy-host 127.0.0.1 --policy-port 50890 --env-cfg arx_x5 --action-type joint \
    --ckpt no-checkpoint --env-gpu 0 --seed 0 --eval-num 1
```

When updating the policy, restart its server and use the matching client files on the next run. The simulator image can be reused.

### Expected results

Debug evaluation does not call the language-model endpoint or load SAM3. It checks that the server starts and that the held joint action matches the observation.

Simulation evaluation is scored by RoboDojo. Per-task outputs are the benchmark's `eval_result/RoboDojo/<task_name>/` files; episode programs and transcripts are kept under `result_dir`. This README does not state a success rate. Measured scores will be reported in the technical report released on 2027-03-31.

## Configuration

Extra `deploy.yml` keys beyond the shared set:

| Key | Role |
| --- | --- |
| `robot` | `robodojo_xpl_rgb`: the robot the programs are written against, RoboDojo's default observation (three colour images and the robot's state) |
| `model` | the model that writes the programs, by its name at the OpenAI-compatible chat-completions endpoint (or `GCWM_MODEL`) |
| `max_turns`, `budget_s` | Independent episode limits of 300 admitted Python calls and 5,400 seconds by default. The simulator also enforces its own step limit. |
| `images`, `feedback` | `on-motion` returns the latest overview, `on-primitive` returns one per action and `on-sim-step` adds selected review frames when needed. `on-demand` attaches requested views and `none` disables automatic return. Each `python` call can use `image_return=all`, `final` or `none`. `display(image)` attaches processed images. `pure` includes Python output and compact action feedback, including per-arm measurements when available. |
| `openai_options` | `max_context_images` defaults to 40. In milestone mode, exceeding the limit trims older previews in one pass toward 60% of capacity (24 by default). The newest view, opening, latest checkpoints and current batch take priority, in that order, subject to the hard limit. `nudges` sets the number of text-only replies tolerated before the episode ends. |
| `poll_s` | the longest the policy server holds one `get_action` before answering "wait" |
| `wrap_up_s` | the longest the verdict's acknowledgement waits for the episode's record to be written |
| `result_dir` | where each episode's record is written, relative to this directory |

Environment variables: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `GCWM_MODEL` (above); `SAM3_CHECKPOINT_PATH` (default `./checkpoints/sam3.pt`); `GCWM_RESULT_DIR` overrides `result_dir`.

New milestones start `pending`. Selecting one with `plan.set_next(mid)` makes it `active`. The framework automatically calls `verify.check_result` on each returned action for the selected milestone. For independent arm goals use `robo.move_both(left, right, milestones=dict(left=left_id, right=right_id))`. This mapping lasts one call. A shared ID produces one record. Local checks are stored in the episode workspace under `harness/verify.jsonl`.

Submit observed evidence with `verify.check(mid, ok=True, evidence=claim)`. Milestones require independent approval by default. An unsuccessful check keeps the outcome `active`. Repeating a success claim for a completed outcome returns `already_completed` without a new review or screenshot. To reassess it, call `plan.recheck(ids, reason=reason)` and submit fresh evidence. The first reopened ID becomes the default for subsequent actions. The archived checkpoints and three-view images remain under `result_dir/<episode>/milestones/`. RoboDojo judges episode success independently.

The verifier can decide immediately or inspect evidence in up to two rounds of four read-only calls each. It can request original views, measure current geometry and evaluate bounded numeric expressions. Only previously delivered historical views are available. All rounds share the review deadline. Each model request counts toward usage. Inspect `milestone_review_tool` events in `openai_events.jsonl` for measurements and `request_log/request_ids.jsonl` for the corresponding requests.

### Observation

The policy uses the three RGB images, robot state and official task description from the default ARX-X5 client. It ignores optional depth images and camera matrices. The adapter bundles the public calibration inputs below so it can run on a separate machine without downloading assets or inspecting the simulator.

- **Intrinsics.** The opening prompt includes the fixed matrices available through `robo.intrinsics`. For the original 640×480 images, the policy follows [CameraManager](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/camera_manager/camera_manager.py) and the [camera templates](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env_cfg/camera/template.py). Both focal entries equal image width times focal length divided by horizontal aperture. The principal point is the image centre.
- **Extrinsics.** `robo.camera_meta(camera, step=s)` returns a camera-to-world transform. The head uses [camera_config.yml](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env_cfg/camera/camera_config.yml). Each wrist uses the observed world pose of `link6` at the requested action step, the two fixed joints in [X5A.urdf](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/main/Assets/Robots/x5/X5A.urdf) and the optical offset and rotation in [robot_config.yml](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/main/Assets/Robots/x5/robot_config.yml). These calculations assume the published default mounts and optics. Changes or randomization require matching calibration.

Where an object is, is measured from its masks in the cameras that see it (SAM3): the head camera's mask bounds the object's footprint on the table, a wrist camera that sees the same object settles its height. That is good to a few millimetres for things up to about 6 cm tall, worse for tall things only one camera sees, and it cannot measure what does not stand on the table (an object in the gripper, on another object, in a rack).

The archive stores all received frames under `steps/NNNN/sim_NNN/`, final snapshots under `steps/NNNN/final/` and opening views under `steps/0000/`. Each step's `frames.json` lists frames in receive order. The model can call `robo.sim_frames(step=3)` to read the previously shown frames and cameras from action 3 as RGB NumPy arrays.

## Notes

- **What the policy reads.** The observation RoboDojo's client builds and nothing else: the colour images, the joint and end-effector state and the task's official description. No depth, no camera matrices, no object poses, no layout file, no success signal, no simulator handle: the policy server is a separate process that sees only what the protocol carries.
- **What is built in.** Camera calibration follows the public files listed above. Other fixed assumptions include the arm bases, link geometry, joint limits, tabletop dimensions and gripper opening-to-width relation. These come from public configuration or prior simulator measurements and are shared across tasks.
- **What the model is told.** One text for every task (`GCWM/src/GCWM/knowledge/robodojo_xpl_rgb.md`): how the tools behave and how to judge progress from images. It holds no task recipes and no scoring details: the only task-conditioned text is the task's official description, passed verbatim, and the final state an episode has to end in is read from that description.
- **`deploy.py` differs from `demo_policy`'s in three places**, each because the policy is a program a model writes while the episode runs: `get_action` is asked again while it answers "wait" (a model thinks for minutes; no request is held longer than `poll_s`); an empty answer means the program has finished (see below for how the episode then ends); every observation carries the episode's step count and limit (`additional_info["robodojo"]`), which the program budgets its motions by, and the verdict is reported back through the protocol's `trial_end` once the episode is over (it is recorded, the model never sees it). A task the program completes ends on its own: RoboDojo checks the scene after every action and ends the episode as soon as its checks pass. If the program finishes and the episode is still running, the scene did not meet the checks, so `deploy.py` marks the episode failed (it clears the environment's success flag and calls `is_episode_end()` once more), and RoboDojo scores it by the progress stages it reached. The flag has to be cleared: RoboDojo starts every episode with it set and counts an episode that returns with it still set as a success. Clearing it can only lower a score, never raise one. `policy/JoyAI_VL` and `policy/GPT_6_Astra_Direct_EEF/inspect` in XPolicyLab end early episodes the same way. `deploy.py` reads the step count and the step limit from the environment object, and nothing else; the task's name, the eval seed and the layout are not sent to the policy server, and the task card the model reads names neither the task nor the seed (RoboDojo Agent Track rule, sections 1 and 6).
- **Cost.** `max_turns` counts Python calls. Model requests, retries and the final response can have different counts.
