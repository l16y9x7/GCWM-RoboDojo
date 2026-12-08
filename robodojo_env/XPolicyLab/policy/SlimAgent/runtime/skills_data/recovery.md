# Recovery, reach and finishing

After an unexpected outcome, stop the dependent plan. Inspect current images, actual arm state,
and the result's `ik_error`, `partial`, `blocked`, `stop_reason` and final pose. A successful command
does not confirm object state; a blocked move does not identify a collision or measure force.

In Slim's safety mode, an unreachable pose is refused without approximate replacement or implicit
joint fallback. A tracking error discards the remaining waypoints after bounded settling. Choose
a meaningful change based on current evidence; never repeat the same unreachable target or recovery
twice. Do not open a supporting gripper merely because movement failed or holding is unknown.

Reach depends strongly on pitch and height. A downward wrist can reach low positions well but
cannot simply be raised arbitrarily high. For high/far targets consider a feasible tilt or another
arm; rotating a held object requires a separate inspected free-space phase. Explicit joint paths
and home still require visible clearance; they are not general collision-free escape commands.

Use `sk.check_reachability(arm, candidates, path="line")` to compare up to eight explicit
alternatives in one read-only call before another motion attempt. Candidates are XYZ lists or
dicts with `xyz` and optional `pitch`, `yaw`, `roll`; shared angles may be supplied as keywords.
Inspect each result's `kinematically_feasible`, `reason` and source `native_step`. The test checks
IK/path/table constraints from the current pose, executes nothing, and never certifies scene or
held-object clearance. `Result.ok` means at least one candidate is feasible, not that movement
occurred or recovery succeeded. Select a visibly safe candidate deliberately; do not auto-execute
a list of proposals or treat old preflight results as current observations.

Re-localize after moving contact or removing occlusion. A lost/low-score SAM3 detection can mean
occlusion or the wrong match, not object disappearance. If a part slipped, establish its actual
position before attempting a regrasp. Objects that left the table may be unrecoverable. There is
one episode and no reset. Use `sim_frames`/`artifact` only to inspect recorded evidence; historical
frames are not current observations. Report uncertainty rather than inventing a successful step.

`home` preserves the last gripper command and uses a joint swing after an initial lift. Use it only
when the task's required final state permits it and the route is clear. Release a held object only
when placement/support has been verified and the task calls for release; never release solely to
make homing easier. A task requiring continued holding, insertion or contact may forbid both.

For contact pushes, choose a short approach and push direction from current geometry. A fingertip
extends beyond the grasp point; a stopped-short pose can be the intended contact. Judge the visible
effect instead of treating `reached=False` as proof that nothing happened, but stop if obstruction
or object instability makes continuing uncertain.

`sk.push_along(arm, start_xyz, end_xyz, stage=..., pitch=90, yaw=None)` requires
an explicit stage. Reuse the same bound `sk` and route arguments throughout:
`approach` only moves to the start with an open gripper; after inspecting its images,
`prepare` only closes the gripper; after inspecting contact, `push` only follows the
line to the end while retaining orientation and the prepared gripper command.
Stages cannot be skipped. Changed position/orientation/grip does not trigger an
implicit corrective move: inspect and explicitly restart approach when appropriate.
Each successful stage is `needs_verification`, including end-point arrival; it does
not prove the intended object moved. A failed/partial push requires replanning.

Only one state-changing robot API is allowed per model reply, even across several
Python tool calls. `observation_required` means the additional action was not sent;
finish recording the previous result, inspect returned images and decide in the next
reply. Do not record this boundary refusal as a physical failure or try to bypass it.

One read-only diagnostic call:
```python
print(sk.snapshot())
# Inspect evidence, name the failure and choose one changed recovery phase.
```
