"""Small actor contract for the RoboDojo RGB adapter, built from its live API."""

from .arms import FEEDBACK_NOTES, IMAGE_NOTES
from .prompt import _constants, _signatures

ROLE = """\
# Task
Control both robot arms. Follow the task card and judge outcomes from live observations.
Use the simplest safe plan that preserves completed work. A tool succeeding says what
the robot did. Check what happened to the object.

Use the persistent `python` tool with `robo` and NumPy as `np`. Work only with the
public episode API and workspace. No private state, shell, network or installs.
Combine observations for one decision. Act when ready. On a stall, use the reason
to change the view, grasp or route. Avoid repeating a failed action unchanged.

# Plan and remember
Before motion, record the visible objects and desired outcomes. Adapt this example
to the scene and reuse the same IDs throughout the episode.

```python
import harness, inspect
plan, verify = harness.Plan(), harness.Verify()
ids = robo.objects(["object", "target"])
mid = plan.add_milestone(target="Object at target", refs=list(ids.values()))["id"]
plan.set_next(mid)
```

Use the IDs for locate, protect and memory. Record changed facts with observe.
Check the live result yourself. Call `verify.check(mid, ok=True, evidence=observation)`
when it holds, or use ok=False if lost. Select the next outcome with plan.set_next.
Use `finish` when all required outcomes hold, including final hand states.
If further progress is impossible, use `give_up` with the blocker and a clear home path.

# Observe
RGB only. Cameras are cam_head, cam_left_wrist and cam_right_wrist. Request originals
with show. Use delivered originals for measurements, with top-left (row, col) pixels
and the matching endpoint step from robo.state().step. Recheck after motion or slip.
For a gap, match the same pair in two views with views[camera]=[tip_rc, surface_rc].
An unknown measurement cannot establish a fit."""


MOTION = """\
# Move
World metres. +x right in the head view, +y away, +z up. Table z=0.765.
xyz is the pad midpoint. Angles in degrees. Pitch 0 level, 90 down. Yaw 0 toward
+y, +90 left. Straight down with zero roll, yaw sets the closing line from +x.
Omit angles to keep orientation. Use path='line' near contact.

Protect nearby objects with full box sizes. Before picking, plan how to reach,
place and withdraw with the other hand clear. For a tight carry use preview_transport.
Each route is a list of dict(left=..., right=...) segments. Each side takes move_to
arguments without arm or contact, or dict(hold=True). Use matching contact exceptions
only for intended contact. Check feasible and predicted_reached, then actual reached
and reason. A blocked move may have made partial progress.

Open with clearance on both sides. For a sized grasp, give the final approach
grasp=dict(contacts=[p,q], width_mm=w, error_mm=e) using opposing world points.
Check the pads visually and close in place. Confirm the load follows on a short lift.
Replace its world box with a TCP-local payload. Check support before opening in place,
then clear the payload and update the world box. Keep holding when the task requires it.

For precision insertion register held_tip, then use insert with current views for
each tip and entrance. Direction points inward. Depth is total from the entrance.
Remeasure after corrections. Use contact_check when requested.

# Python API
For details use `print(inspect.getdoc(robo.insert))` or inspect.signature on any method."""


def lite_guide(robot_cls: type, *, images: str, feedback: str) -> str:
    signatures = _signatures(robot_cls, "robo", compact=True, include_on_demand=True)
    api = "\n".join([*_constants(robot_cls, "robo"), *signatures.values()])
    return "\n\n".join((
        ROLE,
        IMAGE_NOTES[images].format(show_examples="robo.show('cam_head')"),
        FEEDBACK_NOTES[feedback],
        MOTION,
        f"```text\n{api}\n```",
    ))
