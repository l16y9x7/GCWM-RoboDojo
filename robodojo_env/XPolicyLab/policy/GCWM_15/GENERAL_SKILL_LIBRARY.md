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

## Choosing a skill

Start each skill with a short dictionary. On later calls for the same skill,
report only new evidence, changed parameters or the next check. One milestone
may need several skills. Approach, routine transport and retreat are phases of the current skill.
For example, Pick names the contact and grip, Place names the destination and
release condition, and Transfer changes which hand supports the object. Use
live world coordinates or Python variables. The agent implements each intent
using the methods below. These dictionaries require no separate tool call.

For Pick, choose `grasp_part` to support the intended operation and leave other
contact sites accessible. `approaching_direction` names the source side in world
coordinates. `closing_axis="across"` closes across the chosen part's long axis.
Use `robo.preview_pick` with its local measured center, span and heading. For a
horizontal pinch, `robo.measure(pairs, record=(obj, grasp_part))` can supply these
from two opposing edges in multiple views at this step. Check the visible edge
height against the desired contact height. Each
candidate is a pair of open-jaw moves for `preview_transport(approach=...)` or
individual `move_both` calls. Inspect actual pad overlap before closing. A
`tip_only` candidate reaches the part near the end of the fingers. Verify the
object follows on a test lift. A manual entry can attach the same `pick` intent.

Transfer, Insert and Home each have one executable method with an optional
`preview=True` path check. Other intents use arm primitives. This robot has
a fixed base. `move_to` positions an arm and does not move the base.
Saved scripts may still use the old names `handoff` and `preview_home`.

Select the current outcome with `plan.set_next(mid)`. The framework checks
each returned action locally. For separate outcomes, use
`robo.move_both(left, right, milestones=dict(left=left_id, right=right_id))`.
This assignment applies to one call. Include gripper-only commands and omit
any side using `dict(hold=True)`. Use the same ID for a shared outcome or omit
the mapping when only one milestone is active. Submit observed evidence with
`verify.check(mid, ok=True, evidence=claim)`. To reassess a completed outcome,
first call `plan.recheck(ids, reason=reason)`. This selects the first reopened ID.

### Preview accuracy

Require both `feasible` and `predicted_reached` for a segment or route.
Each arm's XYZ command can tighten `position_tol_mm` (default 10) and
`angle_tol_deg` (default 5). Keep these limits when executing. A nearby IK
solution (`approximate`) is usable within both limits. Inspect actual arrival.

### Slide on a flat support

Choose Slide when the task allows a shift on the same surface and the whole
object can stay supported. Choose Pick if the object must clear an obstacle
or neither side provides a secure contact.

```json
{"milestone":2,"skill":"Slide","phase":"test","args":{"arm":"left","object":"part","mode":"pull","contact_xyz":"p","delta_xy":"d"},"check":"The part follows the stroke without yaw or tilt."}
```

Use world metres. `contact_xyz` is the point on the object. Offset the TCP
for the chosen finger. `delta_xy` is the desired displacement of the object.
For `push`, bear against the near side. For `pull`, reach beyond the far
side and draw it back by pressing against that edge. Keep the force line
near the centre and check clearance for both fingers.

1. Protect the object and its neighbours. Leave the object in the world
   model throughout the slide. Use a two-arm segment at the original contact
   pose in `robo.preview_layouts(name, [segment], shifts_xy=[delta_xy])`.
   Check `layouts[1]["sweep"]["clear"]` for table edges and registered
   obstacles. Check the actual support boundary and any unseen hazards separately.
2. Preview the real hand motion with `robo.preview_both` and use the same
   segment in `robo.move_both`. Allow contact only between the working
   fingers and the named object
   with `contact=dict(arm=arm, obstacle=name, body="gripper", start=fraction)`.
   Allow contact only near the end of entry. Use `start=0` only when already
   touching. Keep clear of the table.
3. Use a level line at fixed wrist orientation and gap with `robo.KEEP`.
   When contact response is unclear, consider a short first stroke of about
   20 mm. Longer strokes are allowed. For a supported stroke, name the registered object
   and use `body="gripper", start=0` once at its edge. The host checks the
   finger gap and the moving box against both arms, including the other
   hand's load. An already open hand gets the same checks with `OPEN`.
   Index 0 in a layout report only describes staying in place.
4. Check `motion.slide` when present. The host compares the two
   head views. Read `travel_mm` and `yaw_deg` when available. A returned
   `center` and `size` mean the box was updated using measured travel and
   cumulative rotation. If another action ends the call, see `motion.previous_slide`.
   `followed` and `confirmed` both describe travel during that stroke.
   Without a reliable track, the next sweep may use a local prediction.
   The absolute object position remains unverified. When the position matters,
   two agreeing live views via `robo.locate(name)` can refresh the box.
   A `protect` edit alone cannot establish follow-through. On measured drift
   or stall, back away and establish new contact. Check the settled pose and
   measure any required edge distances separately.

### Carry with both hands

Choose Carry when both hands must share one load through the move. Choose Hold
when one hand supports an object while the other works. Choose Transfer when
support passes from one hand to the other. Two independent Picks can also run
in parallel and retain their own checks.

```json
{"milestone":2,"skill":"Carry","phase":"test lift","args":{"object":"wide load","left_contact":"left edge","right_contact":"right edge","target_pose":"centered and level","support":"destination surface"},"check":"both ends rise together without tilt or slip"}
```

Measure both contacts, balance the load and plan clearance for the whole object
and the retreat. Test lift a short distance together. Inspect both ends before
travelling. For translation, add the same world displacement to both TCPs.
For a rigid turn, transform both positions and orientations about the same
object pivot. Keep both grips throughout each short segment.

Use `robo.preview_both` and `robo.move_both` with matching arguments, line paths
and `robo.KEEP`. The arms start together but the shorter path waits. Compare
preview `joint_targets` counts and slow the shorter side or subdivide if needed.
Even equal counts cannot guarantee a fixed relative pose. Stop if either hand
lags, slips or loses contact. Restore support before correcting either grip.
Lower together, confirm support at both ends, release separately from descent
and verify stability.

Register a shared rigid payload on one arm. For a short segment already in
contact, pass `contact=dict(arm=other, obstacle=payload_name, body="gripper", start=0)`
to both preview and execution. The registered arm determines the name
(`"left_payload"` or `"right_payload"`). The checker accepts one contact
pair per segment. If seating would require another simultaneous exception,
keep the protections and revise the approach or stage on safe support.

## Skill catalog

| Skill | `robo` interface | Capability and result |
| --- | --- | --- |
| Observe robot and task state | `robo.task`, `robo.state(step=-1)` | Read the authoritative task instruction, both arms' joint and end-effector state, gripper opening, and episode budget/truncation state. Historical recorded states can be selected by step. |
| Inspect camera images | `robo.image(camera, step=-1)`, `robo.show(camera)` | Read RGB images from the fixed head camera or either wrist camera. `show` requests a selected current view as model feedback. |
| Find objects by description | `robo.segment(text_prompt, camera, min_score=0.2)` | Run SAM3 text-conditioned segmentation and return whether a match was found, its score, pixel centroid, area, and bounding box. A match is a best textual match, not identity verification. |
| Estimate object geometry in 3D | `robo.locate(text_prompt, camera, min_score=0.2)` | Measure a segmented object in the table/world frame, returning its center, top height, height, footprint dimensions and long-axis direction when measurable. Multiple camera views can constrain the estimate. Single-view height is uncertain. |
| Ground an image pixel in the world | `robo.back_project(row, col, camera)` | Map a selected pixel ray to the visible world surface and return its 3D point. Thin parts, edges, or occlusion can make a pixel ambiguous; a segmentation centroid is usually a better target. |
| Move an arm to a Cartesian pose | `robo.move_to(xyz, arm, gripper, pitch, yaw, roll, path, speed=1, opening=None, gap_mm=None)` | Set speed from 0.05 to 1. Lower values subdivide the same joint path. With OPEN, request the total pad separation in gap_mm (up to 88 mm) or supply the raw opening fraction. Each moving side of `move_both` accepts the same options. |
| Observe settling | `robo.wait(steps)` | Advance the simulation while holding both arms and repeating their grip commands. Returns steps used and whether the episode ended. |
| Check precision contact | `robo.contact_check(arm, purpose, step=s, camera=opposite, edges=edge_pixels)` | In the latest opposite wrist image mark each named entrance for `"insert"` or support edge for `"release"` at distinct original (row, col) pixels. Renew after motion or partial release. |
| Insert along an axis | `robo.insert(target, direction, depth, arm=arm, paired_views=marks, step=s)` | Register the held tip and mark each tip and entrance in two current views. For one pair use `views`. For multiple pairs register `required_pairs=names`. Preview, check contact and execute the same stroke. Measure progress at each pair before increasing the absolute depth from the entrance. After slip, stabilize and register the tip again. |
| Consult an official example | `robo.demo()`, `robo.demo(frames=selected_frames)`, `robo.demo(start=first, end=last)` | Choose frames from the labelled grid or gripper events. Inspect the corresponding three-view frames and measure poses in the live scene. |
| Open, close, and preserve a grasp | `robo.set_gripper(arm, gripper, opening=None, *, gap_mm=None)`, `robo.OPEN`, `robo.CLOSE`, `robo.KEEP` | Set or maintain the grip. Read raw feedback and estimated contact width when available. |
| Transfer support between hands | `robo.transfer(giver, stage, pose=None, preview=False)` | Inspect each stage before continuing. Confirm the receiving grip before releasing the giver. |
| Carry one load together | `robo.preview_both(left, right)`, `robo.move_both(left, right)` | Plan paired segments from the shared object pose and check both contacts. |
| Compare approaches | `robo.preview_routes([[turn, approach, entry], alternate])` | Each route takes a list of 1–4 segments or `dict(name=label, segments=steps)`. Each segment takes `left`, `right` and optional `contact`. Results follow input order. Compare up to four routes with the scene and support fixed. |
| Recall attempted approaches | `robo.preview_history()` | Previews are recorded automatically for the current episode. Compare reachable endpoints and predicted obstructions before retrying. When changing object or contact goal within a milestone, call `robo.preview_focus(target, purpose)` in the same Python call as the next preview. |
| Frame a contact | `v = robo.contact_view(arm, tip, seat, direction=axis, tolerance=clearance, also_frame=[far_edge])` | Require `feasible` and `precision_ok` before moving the free wrist. Check visibility and remeasure. If no fresh view remains, change the reference or approach. |
| Check Pick, Place, Transfer or Insert alignment | `robo.approach_gap(marks, axis, step=s, tolerance=clearance)` | Supply all reliable views of the same two marks. For uncertain fits hold the working pose and improve the view. Correct a confirmed offset in free space. Use `refine=True` only for corresponding corners. |
| Compare hand and load travel | `robo.approach_gap(marks, axis, step=s, previous=before)` | Mark the same pad and load features in calibrated views before and after a short stroke. Compare their measured axial travel and uncertainty. |
| Home | `robo.home(arm="both", avoid=None, preview=False)` | Check the lift and joint swing against the table, both arms and optional world boxes supplied as pairs of minimum and maximum corners. Use the same boxes for preview and execution. Inspect carried loads and unlisted objects separately. |
| Inspect motion-time simulator views | `robo.sim_frames(step=-1, sim_step=None)` | Read ordered RGB frames captured by the RoboDojo bridge during a primitive, optionally selecting a frame within that primitive. This is available when the backend records simulator frames. |

## Shared operating rules

- If no feasible progress remains, call the model tool `give_up(reason, avoid=...)` on its own.
  The configured reviewer checks the task, current views and attempts. A denial gives a next check.
  Approval invokes `robo.home("both", avoid=...)` and the policy ends once both arms reach home.
- Read `robo.task` before planning. It is the benchmark's instruction for the current
  layout and is the only task-specific text supplied by the benchmark.
- For a fit, verify the depth and orientation of each independent seat and stability
  on release. If a support shifts, reopen only affected completed outcomes with
  `plan.recheck(ids, reason=...)` and verify them again from fresh evidence.
- Among stable, collision-free directions, prefer one that keeps the working feature and its target visible in the head view. Use wrist views for close inspection.
  Re-localize after contact or movement because earlier object coordinates may be stale.
- Treat `locate` confidence, camera agreement, and diagnostic notes as part of its result.
  A single RGB view cannot determine the height of an arbitrary object without assumptions.
- Use `path="line"` for approaches, descents, and lifts near objects. A joint-space swing
  does not preserve a collision-free Cartesian path. Check `reached`, `blocked`, and
  `ik_error` after motion.
- For large or slippery objects, choose a stable grip that resists slip and rotation.
  Prefer a load-bearing edge or broad pad contact near the centre of mass.
  Switch to Carry when both hands need to share the load.
- During Pick, consider realigning if entry moves the target. A narrower
  opening can squeeze the target. In Lite, `robo.grasp_check(arm)` is optional.
  Use pad overlap, uncertainty and observed contact to decide whether to try
  or change the grasp. A close command starts with the motion.
  The standard policy still requires current pad evidence for precision picks.
  After closing, test with a small lift or pull. Continue once the grasped feature
  moves relative to its support and stays fixed between the pads.
  For hand-to-hand transfer,
  `holding=True` suggests contact and `holding=None` means uncertain.
  In the latter case, inspect the receiver before calling
  `robo.transfer(giver, "release", evidence=..., confirmed=True)` in a later turn.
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
