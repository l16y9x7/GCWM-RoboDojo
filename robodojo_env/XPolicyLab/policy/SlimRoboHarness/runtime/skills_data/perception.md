# Perception: identity, geometry and uncertainty

Use the head view for identity and scene layout; use wrist views to resolve close geometry.
The three cameras are RGB only. Positions are estimates from segmentation and camera geometry,
not simulator object poses or depth. Each call reads the current observation.

1. Describe one object by appearance and location; inspect the mask/centroid and score against
   the image. Similar prompts returning the same centre can be the same object. A mask is not
   identity proof; low confidence or a jump from an earlier good position requires another view.
2. `sk.find(query)` wraps `robo.locate`. Inspect `data["object"]`: `views`, `note`,
   `geometry_quality`, `source`, and whether `center_xyz` exists.
   Two agreeing unobstructed views constrain height better than one. With one view the inferred
   height can be wrong for bowls, tapered shapes and partial masks; do not treat it as exact.
3. Establish a safe wrist observation pose, inspect it, then relocalize before approaching the
   object or its support. Over a low object, a downward wrist view can complement the head view;
   tall/far objects may need a tilted wrist pose within reach. Never blindly use a fixed pose.
4. Re-localize after contact or movement. Cached heights carry their original measurement source;
   reuse requires the same primary image, mask and camera pose, not just matching text.
   That cache and earlier SAM3 records are not new detections in the current image.

`find.ok` reports localization, not trustworthy height or path clearance. Read
`data["needs_observation"]` and `geometry_quality`: `source` distinguishes fresh
multiview, rough/single-view, cached and unavailable measurements. `match` is shape
projection agreement, separate from SAM3 `score`; neither is a calibrated error in
metres. `height_usable` is only a quality gate for the table-supported estimate,
never a collision-free-path certificate. `source.used_cameras` lists contributing
views; missing legacy metadata is unknown. Preserve warnings and source steps.

`center_xyz` is the footprint rectangle centre at half inferred height, not necessarily a useful
grasp point. Handles/spouts pull it away from the main body. `top_z` of a hollow vessel is its rim.
`grasp_yaw` suggests closing across the footprint's narrow side, not a guaranteed feasible grasp.
`locate` assumes an upright object supported by the table: objects in a gripper, stacked, or inside
containers need reasoning from current images and known motion instead of trusting that geometry.

Occlusion can make SAM3 select the gripper or a different object. If the mask lies on the arm,
geometry jumps, or confidence is weak, obtain another view with a separate safe motion; never
release a held object just to obtain a better view. A failed/missing detection does not prove loss.

`back_project(row, col, camera)` intersects a pixel ray with inferred geometry. Rows precede
columns. Check `.surface`: `table` can also be a fallback for a thin/unmeasurable part and is not
proof that a raised coin lies on the table. SAM3 localization never proves contact or holding.

One read-only example, after visually identifying a candidate:
```python
obj = sk.find("description of the intended object")
print(obj)
# End the call; inspect the returned geometry and current images before moving.
```
