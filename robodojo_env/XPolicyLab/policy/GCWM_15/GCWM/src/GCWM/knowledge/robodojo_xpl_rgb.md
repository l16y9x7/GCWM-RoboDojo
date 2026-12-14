# Operating knowledge

## Camera views

- There is no depth image. Use the head for layout and wrists for contact.
  With automatic overviews, request detail only when needed. Call `robo.show`
  for each needed camera in the same cell after the last motion.
  For Python access via `robo.image` or measurements, only delivered views
  are accessible. Once its overview arrives, read the original in a later call.
  Check state before repeating motion on lookup failure.
- `step=0` selects the opening scene, `step=-1` the latest endpoint. Within-action
  `sim_step` starts at 1 and can skip. `robo.sim_frames` gives RGB in
  `record["images"][camera]`. Camera axes are -z forward, +y up.
  Wrist poses require matching endpoints.

## Measuring a scene

Use `s = robo.state().step` with delivered endpoint images for `approach_gap`,
measured `held_tip` or `insert`, grasp and contact checks. Refresh `s` after
refusals too. Match stationary features in order using original top-left
`rc=(row, col)` pixels.

### robo.segment
  Args  One visible object. `min_score` filters masks.
  Returns  Check `.found`, `.score`, `.centroid` and visual identity.

### robo.locate
  Args  As for `segment`, starting from `camera`.
  Returns  `.found` confirms only a mask. Check `.note` and `.center_xyz` (may be None). Prefer `views >= 2`. `.bbox=(x0,y0,x1,y1)` crops `image[y0:y1,x0:x1]`. Centre assumes table support and includes protrusions. `.top_z` may be a rim. `.long_axis_deg` starts at +x. `.grasp_yaw` spans the narrow side from above. Recheck cached height after motion.

### robo.back_project
  Args  Separate row and column.
  Returns  Surface `.xyz`. Check `.surface` for table fallback.

### robo.intersect_plane
  Args  Pixel(s) with `z` or plane `point` and `normal`.
  Returns  World xyz. Parallel or backward rays raise ValueError.

### robo.project
  Args  One xyz or N×3 points at the camera step.
  Returns  Unclipped rc or N×2 pixels.

### robo.check_projection
  Args  Match `observed` to projected shape.
  Returns  `rc`, `in_frame`, `error_px` if observed. With `overlay=True` use `display(result["image"])`.

### robo.triangulate
  Args  List of `(camera, rc, step)` from 2+ separated views. Match one point or N×2 pixels.
  Returns  Require `consistent` per `xyz` (ray `angle_deg` ≥5°, each `error_px` ≤5). Weak parallax can raise ValueError.

### robo.approach_gap
  Args  `views[camera]=[tip_rc, surface_rc]` in 2+ originals at `step=s`. Give world approach vector, lateral `tolerance` and optional `axial_tolerance` (m). Use `refine=True` only on matching distinct corners. Keep `pixel_error_px` at 2 unless calibrated. Pass `previous` with `measurement_id` only for the same features and direction.
  Returns  `cameras` selected by uncertainty. Use `gap_m` (positive ahead) or `travel` only if `result["status"] == "measured"`. Check axial `error_m` and `lateral_error_m`. With `tolerance`, `precision_ok` checks uncertainty, `alignment` lateral fit. For precise offsets, `lateral_delta_xyz` points sideways from tip to target in world metres. Remeasure after correcting. Follow `next_action`.

## Motion calls

- World metres. +x right in head view, +y away, +z up. Table z = 0.765.
  Bases x = ±0.30 (left negative), y = -0.45.
- `tcp_pos` lies 0.145 m ahead of `eef_pos`. Pads span ±0.012 m along
  fingers from TCP, fingertips extend 0.013 m.
- Pitch 0° level, 90° down. Yaw 0° toward +y, +90° left. Roll turns
  fingers about this axis. Level with zero roll, fingers close horizontally.
  Straight down, yaw sets closing line counterclockwise from +x as seen from
  above, roll reads 0°. Joints in radians, `eef_quat` [w,x,y,z].
- Commands block. Check `tcp_pos` after contact or partial motion and
  `robo.state().arm(arm).gripper` for opening. `robo.wait` maintains both grips and poses.

### robo.move_to
  Args  `xyz` sets pad midpoint (m). Omit `pitch`, `yaw` and `roll` (degrees) for translation at the current orientation. Use `path="line"` near contact. `"auto"` may use a joint swing. Use `"joint"` only in clear space. Lower `speed` (0.05–1) adds steps. Tolerances only tighten 10 mm and 5°.
    With both hands loaded, single turns ≥45° are blocked. For required alignment or tilt, free a hand first or verify support between stages. Never split camera turns.
  Returns  Check `.reached`. On miss read `result.reason or result.ik_error`, `.dist_to_target_m`, `.orientation_error_deg`.

### robo.move_both
  Args  Each side takes a `move_to` dict without `arm` or `contact`, `dict(hold=True)` to stay still or `dict(gripper=gripper)` for OPEN/CLOSE only. Share `contact`. Only execution takes `milestones`.
  Returns  Check `.reached`, `.left` and `.right` (Move, Gripper or None on hold or rejection), `.reason` and `.steps_used`.

### robo.set_gripper
  Args  `robo.CLOSE` or `robo.OPEN` in place. OPEN takes `gap_mm` in (0, 88] or `opening` in (0, 1]. Omit both to open completely.
  Returns  Check `.opening` and estimated `.width_m`. Verify visually if `.holding` is None.

### robo.contact_view
  Args  Choose an empty, unassigned hand. Its wrist and stationary `reference` must frame all points. For precision give `direction`, lateral `tolerance` and optional `axial_tolerance` (m). List extra pairs in `also_frame`. A trailing point needs framing only, e.g. `also_frame=[far_edge_xyz]`.
  Returns  Plans without moving. Require `v["feasible"]` and, with `tolerance`, `v["precision_ok"]`. Insufficient precision returns diagnostics only (`predicted_lateral_error_m`, `predicted_axial_error_m`, `cameras`). `robo.move_both(**v["move_both"])` moves the observer. Check `v["camera"]` for occlusion and remeasure.

### robo.contact_check
  Args  At `step=s` mark each entrance (`purpose="insert"`) or support edge (`purpose="release"`) for the working arm in distinct original pixels. Use `edges={name: (row, col)}` with one camera or `{name: camera}` matching every edge.
    For ordinary flat release in place only, use `flat_support=True` and at least two visible support edges including the far edge. For fits and handoffs verify every required contact.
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
  Returns  Require `result["feasible"] and result["predicted_reached"]`. Read `reason` on refusal. Feasible plans include `final_joints` and, for xyz, `position_error_mm` and `angle_error_deg` under `left` or `right`. `approximate` flags nearby IK.

### robo.preview_routes
  Args  Per route give 1–4 segments (`left`, `right`, optional `contact`) in a list or `dict(name=label, segments=steps)`. End at support change.
  Returns  `selected_index` picks the first `result["routes"][i]` in input order with `feasible` and `predicted_reached`. If ready, use `if result["next_move"]: r = robo.move_both(**result["next_move"])`. Map milestones as usual. Errors are per-arm maxima. Check `reason` and zero-based `failed_segment`.
    Both previews may report `collision.hand_section` and `collision.entry`. Compare advance to first obstruction with minimum stable advance from segment start (mm).

### robo.preview_layouts
  Args  Protected support name and one original `preview_routes` route. First omit `shifts_xy` for nearer and centred options, then try 1–3 nonzero (dx,dy) shifts (m) if needed. Only the last segment follows the support unless `last_n` is set. Select `arm` if both move.
    Before pickup use `robo.preview_layouts(base, [exit_pose, approach], pickup=dict(name=part, xyz=grasp_tcp, gap_mm=held_width))`. Give pre-lift world TCP and held gap (mm). The part stays protected during the sweep and becomes a temporary load for transport. Start with a clear exit at grasp orientation, other arm held. Omit grip commands. Without `pickup` start at current hands.
  Returns  `layouts[0]` is current. `passing_indices` require a passing route and clear straight box sweep for shifts. Read `coverage`, `route`, `sweep` and `head.px_per_cm` (scale only). Verify relocation, pickup through exit, visibility and stability separately.

### Grasp

With `robo.OPEN`, set `gap_mm` ≥
`upper_width + 2 * (centering_error + clearance_per_side)` in millimetres.
If it exceeds 88 mm between pads (44 mm travel per finger), change grasp.
Raw opening depends on the controller.

### robo.grasp_check
  Args  At `step=s` give `pads=(first_pad_text, second_pad_text)` with distinct descriptions, `depth` as overlap text and one camera or two in pad order. Set `aligned=True` only with clear contacts. Use `cancel=True` alone to abandon.
    Include `grasp=dict(contacts=[p,q], width_mm=w, error_mm=e)` on each final entry pose in preview and execution. Give opposing load-bearing world points (m), maximum entry width and position uncertainty (mm). Required before sized or guarded closure. Supply here if missing or remeasured.
    For shallow grips on two measured flat faces only, use near-edge midpoints and add `surface_mm=dict(along=[dx,dy,dz], height=h)` inside `grasp` with common near-to-far world vector and full usable height across each pad (mm).
  Returns  `result["status"] == "ready"` permits one stationary close. `aligned=False` yields `"needs_view"`.

### robo.transfer
  Args  Only 'open' (receiver) and 'release' (giver) accept `gap_mm` or `opening`. Only 'approach' (receiver) and 'withdraw' (giver) take `pose=dict(xyz=..., gripper=robo.KEEP)`.
    Repeat `contact` while touching a registered load. After sized opening pass receiver `grasp_check` before 'close'. The giver stays closed. Inspect both wrists.
    For precision run giver release `contact_check`. Use 'release' with nonempty `evidence` of receiver support. If receiver `.holding` is None, set `confirmed=True` only after visual confirmation. If unsure keep giver closed. Verify retention and disengagement before 'withdraw'.
  Returns  Require `feasible` and `predicted_reached` in preview. Complete any `prerequisite` and preview again. Execution `.reached` confirms motion only.

### Insert

Keep the entrance, axis and tolerance fixed across strokes. Set `tolerance`
within the tightest clearance. After slip or regrasp, clear and register the tip again.

### robo.held_tip
  Args  After test lift mark a rigid tip with `views={camera: tip_rc, ...}` at `step=s` in 2+ views. List `required_pairs` by name, reference first. Reset with `clear=True`.
  Returns  `xyz` and world `tip_offset` measured or predicted (no views). Remeasure on `unknown`.

### robo.insert
  Args  `target` is entrance xyz or text. `direction` points inward in world axes. Text needs two views or `plane_point=[x, y, z]` on entrance plane (m, normal `direction`). `depth` is total depth from the entrance (m).
    Give world TCP-to-tip `tip_offset` or `use_held_tip=True`. For measured strokes register the tip, omit both and use `step=s` with 2+ views per pair. `refine` follows `approach_gap`.
    Use `views[camera]=[tip_rc, entrance_rc]` or for multiple pairs `paired_views={name: {cam: [tips[name][cam], entries[name][cam]] for cam in cameras} for name in required_pairs}`. Match `contact_check` names and target the reference entrance.
    Require `lateral_offset_m + lateral_error_m <= tolerance` for each pair. Reference also needs `error_m < depth` and `error_m < gap_m + depth`.
  Returns  Check `reason` and `next_action` on refusal. For `align` or `retreat` check `correction_reached` and remeasure all pairs. For `advance` or direct strokes check `reached`.

### robo.home
  Args  Select one arm or `"both"`. `avoid=[(min_xyz, max_xyz), ...]` adds boxes for this call only.
  Returns  Require `result["feasible"]` for preview and `result.reached` for execution.

## Unexpected outcomes

- Check the measured pose before closing. A blocked push can still move the object.
  For `ik_error` with zero steps, try shallower pitch, another route or hand.
- `steps_used` counts shared native actions. Rejected pairs may return only
  a reason. If `truncated` is true, motion has ended.
