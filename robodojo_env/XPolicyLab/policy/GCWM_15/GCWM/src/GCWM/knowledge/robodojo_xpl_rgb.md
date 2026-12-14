# Operating knowledge

## Camera views

- There is no depth image. Use the head for layout and wrists for contact.
  Only delivered views are accessible. Once its overview arrives, read the
  original in a later call. If lookup fails, check state before repeating motion.
- Browse `step=0` (opening) or `step=-1` (latest endpoint). Within an action,
  `sim_step` starts at 1 and may skip numbers. `robo.sim_frames` returns RGB
  arrays in `record["images"][camera]`.
- Mark original (row, col) pixels from top left. Camera axes use -z forward,
  +y up. Wrist poses apply only to matching endpoint images.

## Measuring a scene

Use `s = robo.state().step` and delivered images from that endpoint for
`approach_gap`, measured `held_tip` or `insert`, and grasp or contact checks.
Refresh `s` even after zero-step refusals. Match stationary features in order
across views. Use original `rc=(row, col)` pixels.

### robo.segment
  Args  Describe one visible object. `min_score` filters masks.
  Returns  Check `.found`, `.score` and `.centroid`. Verify identity visually.

### robo.locate
  Args  As for `segment`, starting from `camera`.
  Returns  `.found` confirms a mask only. Check `.note` and `.center_xyz` (possibly None). Prefer `views >= 2`. Optional `.bbox=(x0,y0,x1,y1)` crops `image[y0:y1,x0:x1]`. Centre assumes table support and includes protrusions. `.top_z` may be a rim. `.long_axis_deg` starts at +x. `.grasp_yaw` spans the narrow side from above. Height may be cached. Recheck after motion.

### robo.back_project
  Args  Separate row and column.
  Returns  Surface `.xyz`. Check `.surface` for table fallback.

### robo.intersect_plane
  Args  Pixel(s) and either `z` or a plane `point` and `normal`.
  Returns  World xyz. Parallel or backward rays raise ValueError.

### robo.project
  Args  One xyz or N×3 points at the camera step.
  Returns  Unclipped rc or N×2 pixels.

### robo.check_projection
  Args  As for `project`. Match `observed` pixels to projected shape.
  Returns  `rc`, `in_frame`, plus `error_px` if observed. With `overlay=True` use `display(result["image"])`.

### robo.triangulate
  Args  List of `(camera, rc, step)` from 2+ separated views. Match one point or N×2 pixels.
  Returns  Check `consistent` per point before using `xyz` (ray `angle_deg` ≥5°, each `error_px` ≤5). Weak parallax can raise ValueError.

### robo.approach_gap
  Args  Mark the same two features in 2+ originals at `step=s` with `views[camera]=[tip_rc, surface_rc]`. Give the world approach vector. Set lateral `tolerance` and optional `axial_tolerance` in metres. Use `refine=True` only for distinct matching corners. Keep `pixel_error_px` at 2 unless calibrated. Pass `previous` with `measurement_id` for the same features and direction.
  Returns  `cameras` are selected by uncertainty. Read `gap_m` only if `result["status"] == "measured"`. Positive means ahead. Check axial `error_m` and `lateral_error_m`. With `tolerance`, `precision_ok` checks uncertainty, `alignment` checks lateral fit. For a precise measured offset, `lateral_delta_xyz` points sideways from tip to target in world metres. Only correct in free space, then remeasure. Follow `next_action` if present. Use `travel` only when measured.

## Motion calls

- World metres, +x right in the head view, +y away from the robot, +z up.
  Table z = 0.765. Arm bases at x = ±0.30, y = -0.45 (left negative x).
- `tcp_pos` is 0.145 m forward of `eef_pos`. Pads span ±0.012 m along
  the finger from TCP. Allow 0.013 m to the fingertip.
- Pitch 0° is level, 90° down. Yaw 0° points +y, +90° left. Roll turns
  fingers about that axis. At level pitch and zero roll they close horizontally.
  Straight down, yaw sets the closing line counterclockwise from +x as seen
  from above and roll reads 0°. Joints use radians, `eef_quat` is [w,x,y,z].
- Commands block. Check `tcp_pos` after contact or partial travel and
  `robo.state().arm(arm).gripper` for current opening. `robo.wait(steps)`
  maintains both grips and poses.

### robo.move_to
  Args  `xyz` is the pad midpoint in world metres. Omit `pitch`, `yaw` and `roll` (degrees) for translation at the current orientation. Use `path="line"` near contact. `"auto"` may fall back to a joint swing. Reserve `"joint"` for clear space. Lower `speed` (0.05–1) adds steps. Tolerances can only tighten 10 mm and 5°.
    With both hands loaded, single turns ≥45° are blocked. For a required tilt or alignment, free one hand first or verify support between work stages. Never split a camera turn into smaller moves.
  Returns  Check `.reached`. On a miss read `result.reason or result.ik_error`, `.dist_to_target_m` and `.orientation_error_deg`.

### robo.move_both
  Args  Each side takes a `move_to` dict without `arm` or `contact`, `dict(hold=True)` to stay still or `dict(gripper=gripper)` for OPEN/CLOSE only. Pass `contact` alongside both sides. Only execution takes `milestones`.
  Returns  Check `.reached`, then `.left` and `.right` (Move, Gripper or None on hold or rejection). On rejection read `.reason` and `.steps_used`.

### robo.set_gripper
  Args  `robo.CLOSE` or `robo.OPEN` in place. OPEN takes `gap_mm` in (0, 88] or raw `opening` in (0, 1]. Omit both for full opening.
  Returns  Check `.opening` and estimated `.width_m`. If `.holding` is None, verify visually.

### robo.contact_view
  Args  Choose an empty, unassigned hand. Its wrist and stationary `reference` must frame all points. Give work `direction` and lateral `tolerance` (m) for precision planning. Optional `axial_tolerance` limits depth uncertainty. In `also_frame`, list extra feature pairs in order. A trailing point only needs framing, e.g. `also_frame=[far_edge_xyz]`.
  Returns  Plans without moving. Require `v["feasible"]` and, with `tolerance`, `v["precision_ok"]`. Insufficient precision returns diagnostics only (`predicted_lateral_error_m`, `predicted_axial_error_m`, `cameras`). `robo.move_both(**v["move_both"])` moves only the observer. Check `v["camera"]` for occlusion and remeasure.

### robo.contact_check
  Args  Use the working arm and current `step=s`. Mark each entrance (`purpose="insert"`) or support edge (`purpose="release"`) in distinct original pixels with `edges={name: (row, col)}`. Set `camera` to one camera name or `{name: camera}` matching every edge. Combine head and wrist views as needed.
    For ordinary flat release in place only, use `flat_support=True` with at least two visible support edges including the far edge. For fits and handoffs verify every required contact.
  Returns  Require `result["status"] == "ready"` and visual confirmation. Any motion invalidates the check.

## Path checks

- Check wrist and load sweep through turns. Box sizes are full lengths (m).
  On pickup replace the world box with a TCP-local payload. Call
  `robo.clear_payload(arm)` after release.
- Pass identical `contact=dict(arm=arm, obstacle=name, body="payload", start=.9)`
  to preview and execution. This allows just that pair in the final tenth
  of the path. Use `body="gripper"` for fingers. Only loads may touch the
  table. Reserve `start=0` for short segments already in contact.

### robo.protect
  Args  World axes, `margin` in metres. Reuse the name to update.
  Returns  `result["obstacles"][name]`.

### robo.payload
  Args  `size` and TCP-to-centre `offset` use TCP axes (x along fingers, y across gap). Update after slip or transfer.
  Returns  `result["payloads"][arm]`.

### robo.preview_focus
  Args  Use stable nonempty text labels for object (`target`) and action (`purpose`).
  Returns  None. Labels persist within this milestone.

### robo.preview_history
  Args  Defaults to current focus. Pass exact `target` across milestones, optionally filtering by `purpose`.
  Returns  Newest first. Check `current_state`, counts `passed`/`failed` and any `last_reason` or `blockers`.

### robo.preview_both
  Args  One `move_both` segment without `milestones`.
  Returns  Require `result["feasible"] and result["predicted_reached"]`. On refusal read `reason`. Feasible plans include `final_joints` and, for xyz targets, `position_error_mm` and `angle_error_deg` under `left` or `right`. `approximate` flags nearby IK.

### robo.preview_routes
  Args  Each route is a list of 1–4 segments (`left`, `right`, optional `contact`) or `dict(name=label, segments=steps)`. End at a support change.
  Returns  `selected_index` identifies the first `result["routes"][i]` in input order with both `feasible` and `predicted_reached`. `next_move` is its first segment or None. With evidence ready and start unchanged, use `if result["next_move"]: r = robo.move_both(**result["next_move"])`. Map independent milestones as usual. Errors are per-arm maxima. Read `reason` and zero-based `failed_segment` on failure.
    Both previews can report `collision.hand_section` and `collision.entry`. Compare estimated advance to first obstruction with minimum stable advance from that segment's start (mm). Recheck any shorter entry before moving.

### robo.preview_layouts
  Args  Pass a protected support name and one original `preview_routes` route. First omit `shifts_xy` for nearer and centred options. Later try 1–3 nonzero (dx,dy) shifts in metres. Only the last segment follows the support unless you set `last_n`. Select `arm` if both move.
    Before pickup use `robo.preview_layouts(base, [exit_pose, approach], pickup=dict(name=part, xyz=grasp_tcp, gap_mm=held_width))`. Keep the part protected for the support sweep. Its box becomes a temporary load for transport. Give the world grasp point before lifting and estimated held gap in mm. First segment is a fixed clear exit at grasp pitch, yaw and roll, other arm held. Omit gripper commands. Without `pickup` start from current hands.
  Returns  `layouts[0]` is current. `passing_indices` require a passing work route and, for shifts, a clear straight box sweep past registered obstacles and table edges. Read `coverage`, each `route`, `sweep` and `head.px_per_cm` (scale only). Verify relocation, pickup through exit, visibility and stability separately.

### Grasp

With `robo.OPEN`, set `gap_mm` ≥
`upper_width + 2 * (centering_error + clearance_per_side)` in millimetres.
If it exceeds 88 mm between pads (44 mm travel per finger), change grasp.
Raw opening depends on the controller.

### robo.grasp_check
  Args  At `step=s` give `pads=(first_pad_text, second_pad_text)` with distinct descriptions, `depth` as overlap text and one camera or two in pad order. Set `aligned=True` only when both contacts are clear. Use `cancel=True` alone to abandon.
    Put `grasp=dict(contacts=[p,q], width_mm=w, error_mm=e)` on each candidate's final entry pose and execute with it. Use opposing load-bearing points in world metres, maximum entry width across the jaws and position uncertainty in mm. Sized or guarded approaches require these measurements before closing. Supply them here if missing or remeasured.
    For a shallow grip on two measured flat faces, use their near-edge midpoints as p,q and add `surface_mm=dict(along=[dx,dy,dz], height=h)` inside `grasp`. Give the common near-to-far world vector and full usable height across each pad in mm. Never infer flat strips from curved faces or unseen edges.
  Returns  `result["status"] == "ready"` permits one stationary close. `aligned=False` sets status to `"needs_view"`.

### robo.transfer
  Args  `stage` selects the acting hand. Only 'open' (receiver) and 'release' (giver) accept `gap_mm` or `opening`. Only 'approach' (receiver) and 'withdraw' (giver) take `pose=dict(xyz=..., gripper=robo.KEEP)`.
    Repeat `contact` while touching a registered load. After a sized open, pass the receiver's `grasp_check` before 'close'. The giver stays closed. End the Python call and inspect both wrists.
    For a precision grip, run the giver's release `contact_check`. Use 'release' with nonempty `evidence` of receiver support before further motion. If the receiver's `.holding` is None, set `confirmed=True` only after visual confirmation. If unsure, keep the giver closed. Verify retention and disengagement before 'withdraw' as the next motion.
  Returns  Preview requires `feasible` and `predicted_reached`. Complete any `prerequisite` and preview again before acting. Execution `.reached` confirms motion only.

### Insert

Keep the entrance, axis and tolerance fixed across strokes. Set `tolerance`
within the tightest clearance. After slip or regrasp, clear and register the tip again.

### robo.held_tip
  Args  After test lift, mark one rigid tip with `views={camera: tip_rc, ...}` at `step=s` in 2+ views. List multiple `required_pairs` by name, reference first. Reset with `clear=True`.
  Returns  `xyz` and world `tip_offset` when measured or predicted (no views). Remeasure on `unknown`.

### robo.insert
  Args  `target` is entrance xyz or text. `direction` points inward in world axes. For text only, use two views or `plane_point=[x, y, z]` on the entrance plane (world metres, normal `direction`). `depth` is total depth from the entrance (m).
    Supply world TCP-to-tip `tip_offset` or `use_held_tip=True`. For measured strokes register the tip, omit both and pass `step=s` with 2+ views per pair.
    One pair uses `views[camera]=[tip_rc, entrance_rc]`. `refine` follows `approach_gap`.
    For multiple pairs replace `views` with `paired_views={name: {cam: [tips[name][cam], entries[name][cam]] for cam in cameras} for name in required_pairs}`. Match `contact_check` names and target the reference entrance.
    Require `lateral_offset_m + lateral_error_m <= tolerance` for every pair. The reference also needs `error_m < depth` and `error_m < gap_m + depth`.
  Returns  On refusal read `reason` and any `next_action`. With `views`, let `insert` handle one correction at a time. For `align` or `retreat` check `correction_reached` and remeasure all pairs before continuing. For `advance` or a direct stroke check `reached`.

### robo.home
  Args  Select one arm or `"both"`. `avoid=[(min_xyz, max_xyz), ...]` adds boxes for this call only.
  Returns  Require `result["feasible"]` for preview and `result.reached` for execution.

## Unexpected outcomes

- Check the measured pose before closing. A blocked push can still move the object.
  For `ik_error` with zero steps, try shallower pitch, another route or hand.
- `steps_used` counts shared native actions. Rejected pairs may return only
  a reason. If `truncated` is true, motion has ended.
