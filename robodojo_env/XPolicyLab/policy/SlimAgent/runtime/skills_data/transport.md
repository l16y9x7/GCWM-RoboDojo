# Transport and placement: one observed stage at a time

Start only after holding the intended object has been confirmed. Preserve its orientation and
gripper command. Inspect clearance for the entire held object and both arms, not just the grasp
point. IK/table/tracking checks are not a scene collision planner.

`sk.place_at` and `sk.place_on` each execute exactly one stage:
1. `raise`: vertical line at current XY to a selected transit height; inspect the result/images.
2. `translate`: line at the transit height to destination XY; inspect again.
3. `descend`: line at aligned XY to the destination grasp-point height; inspect again.

Use the same target and returned `data["transit_z"]` across calls. The default height is only
a minimum; increase it for observed obstacles plus held geometry, within reach. Never assume
that being above the target also clears everything along the route. Translation is rejected below
the selected transit height; descent is rejected before XY alignment. Partial/failed moves do not
advance a stage. A completed stage remains `needs_verification` until visually checked.

`place_on` requires a support with both `center_xyz` and `top_z`. For `place_at`, calculate the
grasp-point target from the support top plus the actual grasp-point-to-object-bottom offset and
clearance. That offset is not generally the full object height. None of these calls opens a gripper.
Explicit release belongs in a later call after alignment and support are credible, and only if
the task requires release. Verify stable placement after releasing/withdrawing.

Transport does not rotate the object. An explicit orientation change must be a separate inspected
move in free space; check reach, carried extent and wrist limits. Pointing straight down is reach
limited at high Z: do not repeatedly command an unreachable high transit pose. Replan the route,
grasp/orientation or arm rather than accepting approximate IK or an automatic joint swing.

Before an uncertain high/far transit, compare a few explicit waypoints with the read-only
`sk.check_reachability(arm, candidates, path="line")`. Each candidate is an XYZ list or a dict
with `xyz` and optional `pitch`, `yaw`, `roll`; at most eight are checked from the current pose.
Read `data["candidates"]` and each `kinematically_feasible`/`reason`. A passing check proves only
the tested IK/path/table constraints, not scene or held-object clearance. It executes nothing,
does not pick a candidate or advance a stage, and later motions are checked again.

Example of ONE stage, assuming target_xyz was chosen from current observations:
```python
raised = sk.place_at("right", target_xyz, stage="raise", transit_z=chosen_transit_z)
print(raised)
# End this call. Inspect; reuse raised.data["transit_z"] in the later translate stage.
```
