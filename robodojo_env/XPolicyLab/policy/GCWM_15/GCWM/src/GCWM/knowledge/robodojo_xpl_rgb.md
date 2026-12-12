# Operating knowledge for RoboDojo

## Coordinates and contact geometry

- World positions are metres. Positive x goes right in the head view, positive
  y away from the robot and positive z up. The table is at z = 0.765. The
  left and right bases are at x = -0.30 and +0.30, y = -0.45. Measure the
  actual support height wherever an object rests above the table.
- `move_to` targets `tcp_pos`, the middle of the finger pads, 0.145 m along
  the pointing direction from the flange (`eef_pos`). The pads extend
  roughly 0.012 m on either side of that centre along the finger. The tips
  extend about 0.013 m beyond it. Account for the tips when clearing a
  surface, pushing, or estimating how deeply the pads can engage.
- Command angles are degrees. Pitch is 0 level and 90 straight down. Yaw 0
  points away (+y), +90 left (-x). Roll rotates the fingers around that
  direction. A level gripper at roll 0 closes horizontally. Straight down,
  yaw sets the closing line counterclockwise from +x as seen from above,
  and roll reads 0. Omitted angles keep their values. Omit all three for
  translation alone. When turning a load, check its swept volume and wrist travel.
  Joint readings are radians and `eef_quat` uses [w, x, y, z].

## Commands and measured state

- `robo.state().left` and `.right` give the latest arm states. For a variable
  arm use `robo.state().arm(arm)`. Read `tcp_pos` after contact or a partial
  move. Commands block until the primitive returns.
- Gripper commands are signed. CLOSE (+1) squeezes, OPEN (-1) releases and
  KEEP (0) repeats the previous command, including a partial opening. Maintain
  closure during transport. A grip command supplied with a move takes effect
  at the start. Use a separate command for a release that depends on arrival.
- With `gripper=robo.OPEN`, `gap_mm` sets the total pad separation (max 88 mm).
  At entry, use at least `upper_width + 2 * (centering_error + clearance_per_side)`,
  all in millimetres. Measure width along the closing axis. Keep both outer
  finger faces clear on entry. At grasp depth, check both pads straddle the target.
  Raw opening depends on the controller. After closure, `width_m` estimates
  contact span. If `holding=None`, check the grasp visually.
- Near contact use `path="line"` for a controlled approach, lift or withdrawal.
  Omit `speed` for normal travel (default 1). A lower value on move_to or a
  moving side of move_both adds steps along the same path. `robo.wait(steps)`
  advances simulation while holding both arms and grips.
  `"auto"` may fall back to a joint swing. Reserve `"joint"` for clear space.
  A reachable endpoint alone gives no guarantee about intervening obstacles.
  Reach depends on orientation and height. If a downward pose cannot reach
  the desired height, consider a shallower pitch, another route or hand.
- `move_to` allows about 0.01 m and 5 degrees of error. If the remaining
  error is comparable to the grasp clearance, compare `final_xyz` with the
  contact point before closing. A blocked push may still have worked. For `ik_error`
  with zero steps, use suggested alternatives or revise the path.
- Motion checks include registered boxes in `robo.scene()`. Use full lengths
  in metres, padding for uncertainty and fresh views for slip. Replace a
  lifted object's world box with a load box. After release use
  `robo.clear_payload(arm)`. For intended contact pass the same top-level
  `contact=dict(arm=arm, obstacle=name, body="payload", start=.9)` to preview
  and execution. Only this pair may touch over the final tenth of the path.
  Use `"gripper"` for fingers, `start=0` for a short move out of contact.
  Table contact is load-only. Home keeps grip and checks all boxes, plus
  optional one-call `avoid=[(min_xyz, max_xyz), ...]`.
- Insert takes an inward world `direction` and `depth` in metres from the
  entrance. Supply the entrance xyz or name the opening for SAM (two views
  or a known `plane_point`). For one tip, `tip_offset` is the world vector in
  metres from TCP to tip. For measured alignment, register the rigidly held
  tip after the test lift with `robo.held_tip(arm, views=tip_marks, step=s)`,
  marking its original pixels in two current views. For multiple pairs, add
  `required_pairs=names` with distinct names and the reference tip first.
- At stand-off after the final adjustment, mark each tip and its matching
  entrance in at least two calibrated views from the same current step.
  For one pair pass `views={camera: [tip_rc, entrance_rc], ...}, step=s`.
  For multiple pairs set `marks[name][camera] = [tip_rc, entrance_rc]` for
  every pair, then call
  `robo.insert(target, direction, depth, arm=arm, paired_views=marks, step=s)`
  with the reference entrance as `target`. Set `pixel_error_px` to the marking
  uncertainty and `tolerance` within the tightest clearance. If any pair is
  unclear or misaligned, improve the view or realign and re-mark all pairs.
  After slip or regrasp, call `robo.held_tip(arm, clear=True)`, stabilize the
  grasp and register the tip and pair names again from fresh views. Check
  each seat before release. For staged release, open just beyond the held span.
- `steps_used` counts native actions, shared for paired moves. A rejected
  pair can have a reason and no side results. If `truncated` is true, motion
  has ended. There is one episode, so recover in place while it is active.

## Reading the cameras

- There is no depth image. Use the head view for identity and the overall
  layout, wrist views for contact, depth cues and occlusions. Inspect the
  freshest relevant view. Keep earlier images as evidence of change.
- An action step identifies an endpoint (0 opening, -1 latest). A sim frame
  identifies a sample within that action. Frame numbers may have gaps.
  `robo.sim_frames(step=s, sim_step=f)` returns a list of records with RGB
  arrays under `["images"][camera]`. Use explicit step and frame for history.
  Only views already shown are accessible. End a motion call before reading
  its new images. Once its overview arrives, read the original in a later call.
  On lookup failure check state before retrying a motion that may have run.
- Use original camera pixels (row, col) with the origin at top left. Overview
  tiles are offset and scaled. For geometry, use the matching action endpoint.
  The camera-to-world matrix uses local -z forward and +y up. Moving wrist
  poses are available at endpoints only. Avoid projecting an intermediate
  wrist frame with the final pose.

## Measuring a scene

- `locate`, `segment` and `back_project` use the current observation. Describe
  one visible object by appearance. Check score, centroid and identity.
  Similar descriptions can select the same instance. When a box is needed,
  use `s = robo.locate(description, camera)` and check `s.bbox` against that
  camera's original image. It bounds the visible mask as (x0,y0,x1,y1) for
  `image[y0:y1, x0:x1]`, or is None. Refer to the variable in skill arguments.
  Change views if occlusion makes the match doubtful.
- In a `locate` result, `found` indicates a mask match. Check that `center_xyz`
  and other needed fields are present. The estimated centre is halfway up a bounding
  footprint that includes protrusions. A hollow object's `top_z` may be its
  rim. `long_axis_deg` is measured from +x. `grasp_yaw` suggests closing
  across the narrow dimension from above. Choose actual contact points from
  visible geometry.
- A single view leaves height ambiguous and can bias horizontal position too.
  Prefer `views >= 2` with agreement and inspect `note`. With the same text
  a previous height estimate can be reused. Check it if the object moved or
  tilted. The fit assumes table support and may be misleading for held,
  elevated, hidden or irregular objects. For uncertain depth obtain another
  angle, often a wrist view from above while the head sees the side.
- `back_project` estimates a ray intersection. A returned table point can
  also mean the feature was too thin or poorly seen. For a known surface
  use `robo.intersect_plane(rc, z=height)`. When the height matters, match
  the same stationary features in two separated views, in the same order.
  `fit = robo.triangulate([("cam_head", head_rc, step),
  ("cam_left_wrist", wrist_rc, step)])` accepts matched N×2 pixel arrays.
  Use `fit["consistent"]`, ray angles and reprojection errors to select usable
  points for the fit in the same cell. Confirm feature identity in the views.
- For a fine approach, use `robo.approach_gap({"cam_head": [tip_h, face_h],
  "cam_left_wrist": [tip_w, face_w]}, entry_dir, step=frame_step)`. Pick the
  same physical moving feature (pad tip or carried edge) and visible destination in original pixels at the
  same action endpoint. Set `pixel_error_px` to your picking uncertainty.
  A positive `gap_m` puts the surface ahead along the world entry direction.
  `lateral_delta_xyz` points from the moving feature toward its paired destination
  across that axis. Compare it with available side clearance and `position_error_m`.
  `error_m` estimates axial pixel error assuming
  correct matches and calibration. Occlusion or an unknown result calls for
  another view. Remeasure after motion.
- Reuse reliable geometry while the scene is unchanged. After contact,
  recheck affected poses and support heights. For an occluded load compare
  its motion relative to the pads across views. Measure requested object
  displacement on the object itself, allowing for rotation and slip.
