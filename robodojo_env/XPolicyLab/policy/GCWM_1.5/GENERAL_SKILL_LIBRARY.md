# GCWM General Skill Library

## Purpose and scope

GCWM provides a reusable, model-facing robot skill library for RoboDojo's dual-arm
ARX-X5 station. A language model writes and runs short Python programs against the
`robo` API while an episode is in progress. The same API and operating knowledge are
used for every task; the library does not select, store, or tune task-specific plans.

The skills are general across tasks on this supported embodiment, not across arbitrary
robots. They rely on the RoboDojo ARX-X5 kinematics, gripper geometry, table frame, and
three calibrated RGB cameras. The library does not use depth images, simulator object
poses, task success flags during the episode, or a trained vision-language-action
policy. SAM3 is used for text-conditioned image segmentation.

## Skill catalog

| Skill | `robo` interface | Capability and result |
| --- | --- | --- |
| Observe robot and task state | `robo.task`, `robo.state(step=-1)` | Read the authoritative task instruction, both arms' joint and end-effector state, gripper opening, and episode budget/truncation state. Historical recorded states can be selected by step. |
| Inspect camera images | `robo.image(camera, step=-1)`, `robo.show(camera)` | Read RGB images from the fixed head camera or either wrist camera. `show` requests a selected current view as model feedback. |
| Find objects by description | `robo.segment(text_prompt, camera, min_score=0.2)` | Run SAM3 text-conditioned segmentation and return whether a match was found, its score, pixel centroid, area, and bounding box. A match is a best textual match, not identity verification. |
| Estimate object geometry in 3D | `robo.locate(text_prompt, camera, min_score=0.2)` | Measure a segmented object in the table/world frame, returning its center, top height, height, footprint dimensions, long-axis direction, and top-grasp yaw when measurable. Multiple camera views can constrain the estimate; one-view height is explicitly uncertain. |
| Ground an image pixel in the world | `robo.back_project(row, col, camera)` | Map a selected pixel ray to the visible world surface and return its 3D point. Thin parts, edges, or occlusion can make a pixel ambiguous; a segmentation centroid is usually a better target. |
| Move an arm to a Cartesian pose | `robo.move_to(xyz, arm, gripper, pitch, yaw, roll, path)` | Solve inverse kinematics for the requested grasp-point pose and execute a straight-line, automatic, or joint-space path. The other arm is held stationary. Results report reach, blocking, distance, and action-step information. |
| Consult an official example | `robo.demo()`, `robo.demo(frames=[...])`, `robo.demo(start=30, end=60, count=6)` | Inspect a head-camera grid and estimated gripper events. Request selected three-view frames as needed. Measure poses in the live scene. |
| Open, close, and preserve a grasp | `robo.set_gripper(arm, gripper, opening=None)`, `robo.OPEN`, `robo.CLOSE`, `robo.KEEP` | Set or maintain the grip. Read the measured opening and estimated width when available. |
| Return arms to their start configuration | `robo.home(arm="both")` | Return one or both arms to their episode-start joint configuration while retaining gripper state. The result reports whether the target was reached. |
| Inspect motion-time simulator views | `robo.sim_frames(step=-1, sim_step=None)` | Read ordered RGB frames captured by the RoboDojo bridge during a primitive, optionally selecting a frame within that primitive. This is available when the backend records simulator frames. |

## Shared operating rules

- Read `robo.task` before planning. It is the benchmark's instruction for the current
  layout and is the only task-specific text supplied by the benchmark.
- Use the head view to understand the overall scene and wrist views for close inspection.
  Re-localize after contact or movement because earlier object coordinates may be stale.
- Treat `locate` confidence, camera agreement, and diagnostic notes as part of its result.
  A single RGB view cannot determine the height of an arbitrary object without assumptions.
- Use `path="line"` for approaches, descents, and lifts near objects. A joint-space swing
  does not preserve a collision-free Cartesian path. Check `reached`, `blocked`, and
  `ik_error` after motion.
- Check pad contact and whether the object moves with the gripper. After closing,
  `holding=True` suggests contact. At near-zero opening, `holding=None` leaves the grasp
  uncertain. For a handoff in this case, inspect the receiver before calling
  `robo.handoff(giver, "release", evidence=..., confirmed=True)` in a later turn.
- Judge task progress from the images and robot state. RoboDojo does not expose an
  in-episode task-success flag through this API.
- Every native motion step consumes the episode action budget. Stop issuing motion when
  the state reports that the budget is truncated or the episode has finished.

## Implementation and contents

The public API and typed results are defined in `GCWM/src/GCWM/robodojo.py` and
`GCWM/src/GCWM/robodojo_xpl_rgb.py`. The host implements robot motion, inverse
kinematics, RGB segmentation, and color-camera geometry under `GCWM/src/GCWM/hosts/`.
The prompt builder renders the live API signatures and docstrings for the model, then
adds the shared operating guide at
`GCWM/src/GCWM/knowledge/robodojo_xpl_rgb.md`.

The operating guide documents tool behavior, measured embodiment properties, perception
limits, and safe recovery practices. It is shared across tasks and contains no task
recipes. Task-specific plans are generated by the model from the current instruction and
observation; they are not entries in a pre-authored skill catalog.
