# Operating knowledge

## Camera views

- There is no depth image. Use the head for layout and wrists for contact.
  Only delivered views are accessible. Once its overview arrives, read the
  original in a later call. If lookup fails, check state before repeating motion.
- `step=0` is the opening, `step=-1` the latest endpoint. Within an action,
  `sim_step` starts at 1 and may skip numbers. `robo.sim_frames` returns RGB
  arrays in `record["images"][camera]`.
- Mark original (row, col) pixels from top left. Camera axes use -z forward,
  +y up. Wrist poses apply only to matching endpoint images.

## Measuring a scene

- `locate`, `segment` and `back_project` use current views. Describe one object.
  Check identity, score and centroid. Different descriptions can match the same
  mask. For `s = robo.locate(description, camera)`, `s.bbox` is None or original
  bounds (x0,y0,x1,y1). Crop with `image[y0:y1, x0:x1]`.
- `found` confirms only a mask. Check `center_xyz`, `note` and prefer `views >= 2`.
  The estimate assumes table support, half-height and a footprint including
  protrusions. `top_z` can be a rim. `long_axis_deg` starts at +x. `grasp_yaw`
  suggests a top grasp across the narrow side. Verify contacts visually.
- Single views and held, raised, obscured or irregular shapes can bias pose.
  A repeated query may reuse height. Remeasure from another angle after motion,
  tilt or contact. Recheck support heights.
- `back_project` may hit the table. For known height use
  `robo.intersect_plane(rc, z=height)`. Otherwise match stationary points in
  order across separated views as N×2 arrays. For
  `fit = robo.triangulate([("cam_head", head_rc, s), ("cam_left_wrist", wrist_rc, s)])`
  check `consistent`, `angle_deg` and `error_px` in `fit`.
- For `robo.approach_gap(views, entry_dir, step=s)` mark the same
  `views[camera] = [tip_rc, surface_rc]` in at least two current endpoint
  views. Set `pixel_error_px` to marking uncertainty. Positive `gap_m` means
  the destination lies ahead. `error_m` estimates axial uncertainty for correct
  matches and calibration. Compare `lateral_delta_xyz` and `position_error_m`
  to clearance. Change views if unresolved. Remeasure after moving.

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
  `robo.state().arm(arm).gripper` for current opening.
- Use `path="line"` near contact. `"auto"` can fall back to a joint swing.
  Reserve `"joint"` for clear space. Lower `speed` (0.05–1, default 1)
  adds steps along the same path. `robo.wait(steps)` maintains both grips and poses.

## Path checks

- Check wrist and load sweep through turns. Box sizes are full lengths in
  metres. Allow for uncertainty. On pickup replace the world box with a
  TCP-local payload. Call `robo.clear_payload(arm)` after release.
- Pass identical `contact=dict(arm=arm, obstacle=name, body="payload", start=.9)`
  to preview and execution. This allows just that pair in the final tenth
  of the path. Use `body="gripper"` for fingers. Only loads may touch the
  table. Reserve `start=0` for short segments already in contact.

### Grasp

With `robo.OPEN`, set `gap_mm` ≥
`upper_width + 2 * (centering_error + clearance_per_side)` in millimetres.
If it exceeds 88 mm between pads (44 mm travel per finger), change grasp.
Raw opening depends on the controller. `Gripper.width_m` estimates contact
span when measurable. Check `holding=None` visually.

### Insert

- Give entrance xyz or a SAM description with two views or a known `plane_point`.
  For one tip, `tip_offset` is the world TCP-to-tip vector (m). Omit it with
  `views`, `paired_views` or `use_held_tip=True`.
- For measured insertion after test lift, register a rigid tip using
  `robo.held_tip(arm, views=tip_marks, step=s)` with `tip_marks[camera] = tip_rc`
  in two current views. For multiple pairs add `required_pairs=names`,
  reference tip first. Use the reference entrance as `target`.
- At each endpoint pass `views={camera: [tip_rc, entrance_rc], ...}, step=s`
  for one pair. For multiple pairs pass `paired_views=marks, step=s` where
  `marks[name][camera] = [tip_rc, entrance_rc]`. Match names in `contact_check`.
  Set `pixel_error_px` to marking uncertainty and `tolerance` within the
  tightest clearance. Keep the entrance, axis and tolerance fixed across strokes.
- After slip or regrasp, call `robo.held_tip(arm, clear=True)` and register
  again from fresh views once stable.

### Home

Home checks all registered boxes without contact exceptions.
`avoid=[(min_xyz, max_xyz), ...]` adds boxes for this call only.

## Unexpected outcomes

- `move_to` allows 0.01 m and 5° error. For tighter fits compare `final_xyz`
  to target before closing. A blocked push can still move the object.
  For `ik_error` with zero steps, try shallower pitch, another route or hand.
- `steps_used` counts shared native actions. Rejected pairs may return only
  a reason. If `truncated` is true, motion has ended.
