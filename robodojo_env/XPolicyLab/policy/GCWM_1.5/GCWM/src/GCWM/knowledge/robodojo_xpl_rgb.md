# Operating knowledge for RoboDojo

Use the current views, measured poses and task description to choose actions.
The dimensions and tolerances below describe this robot. Treat estimates as
approximate, especially near contact.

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
  and roll reads 0. Omitted angles retain their current values. Joint readings
  are radians and `eef_quat` uses [w, x, y, z].
- With an empty open gripper the planner may exchange the fingers by a half
  turn. Read the actual angles and `note` before using the pose. When turning
  a held object, account for its swept volume and wrist joint travel.

## Commands and measured state

- `robo.state().left` and `.right` give the latest arm states. For a variable
  arm use `robo.state().arm(arm)`. Read `tcp_pos` after contact or a partial
  move. Commands block until the primitive returns.
- Gripper commands are signed. CLOSE (+1) squeezes, OPEN (-1) releases and
  KEEP (0) repeats the previous command, including a partial opening. Maintain
  closure during transport. A grip command supplied with a move takes effect
  at the start. Use a separate command for a release that depends on arrival.
- Measured `.gripper` and `Gripper.opening` range from 0 closed to 1 open.
  The gap is roughly `0.002 + 0.109 * opening` metres. For a narrower approach
  use `robo.set_gripper(arm, robo.OPEN, opening=f)` with `0 < f <= 1`.
  Compare measured `width_m` after closure with the intended contact span.
  At near-zero opening, `holding=None` leaves contact uncertain. A thin object
  may still be held. Even `True` may reflect an obstruction. Verify visually.
- Near contact use `path="line"` for a controlled approach, lift or withdrawal.
  `"auto"` may fall back to a joint swing. Reserve `"joint"` for clear space.
  A reachable endpoint alone gives no guarantee about intervening obstacles.
  Reach depends on orientation and height. If a downward pose cannot reach
  the desired height, consider a shallower pitch, another route or hand.
- `reached` for a move allows about 0.01 m and 5 degrees of error. Inspect
  `final_xyz`, orientation and `note` for precise alignment. With `ik_error`
  and zero steps, use the suggested alternatives or revise the path. With
  `blocked`, check contact and the actual scene before moving. An intended
  push can have worked even when the arm stopped short.
- `home` keeps the gripper command. It can lift briefly then swing joints
  toward their initial angles without planning around objects. Clear the
  path first. Check `Home.reached` and the final state. Home only when useful
  or required by the instruction.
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
  Similar descriptions can select the same instance. Use the image and box
  to disambiguate. Occlusion can produce a confident match elsewhere. Change
  the view if the estimate jumps or disagrees with the image.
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
  For example, `fit = robo.triangulate([("cam_head", head_rc),
  ("cam_left_wrist", wrist_rc, step)])`. Inspect `fit["xyz"]`, ray angles
  and reprojection errors. A small error alone cannot establish identity.
- Reuse reliable geometry while the scene is unchanged. After contact,
  recheck affected poses and support heights. For an occluded load compare
  its motion relative to the pads across views. Measure requested object
  displacement on the object itself, allowing for rotation and slip.
