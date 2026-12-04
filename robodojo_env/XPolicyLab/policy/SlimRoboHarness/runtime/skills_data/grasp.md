# Grasp: approach, close, then establish evidence

Choose top or side access from the actual object and reach. A top grasp suits low objects;
a tall object may need a level or tilted side grasp near its centre of mass. `move_to` controls
the grasp point at the finger pads, not the end-effector link. Fingers extend beyond that point;
leave clearance from the supporting surface. Omitted orientation angles preserve their values.

Keep each phase in a separate Python call when its successor needs new visual evidence:
1. Locate and inspect the object. Approach with an open gripper and stop above/beside it.
2. Re-localize from the improved view. Descend/align on a Cartesian line, then inspect again.
3. Close in its own call. In command-target mode, neither zero nor a successful close proves
   an empty or secure grasp. `holding=None` and `needs_verification` are uncertainty, not failure.
4. Inspect alignment and current images. If the object appears engaged and clearance permits,
   a small straight, orientation-preserving validation lift may test whether the intended object
   follows. Inspect immediately. This is a controlled grasp check, not authorization for transport.
   Formal carrying requires evidence that the intended object follows and remains supported.

Use `verify.check_result` for command progress, then an evidence-based `verify.check` for a
physical milestone verdict. Do not turn the pending result's `ok=False` into a failed grasp.
Never automatically open because holding is unknown or a reported target is zero. With uncertain
engagement, stop and re-observe/re-align; do not perform a blind lateral move or repeated release.

Carry with KEEP after a close (or CLOSE explicitly). Thin parts are easy to miss or slip;
visually check them during small motions. SAM3 position alone is not contact evidence.
For downward grasps, yaw controls the finger-closing direction. Do not rely on an implicit
180-degree flip; motion safety disables it. A top-grasp pose may not reach a high carry height.

Single-phase example, only after approach alignment has been inspected:
```python
grip = sk.close("right")
progress = verify.check_result("grasp", grip)
print(progress)
# End the call; inspect before deciding on a validation lift or recovery.
```
