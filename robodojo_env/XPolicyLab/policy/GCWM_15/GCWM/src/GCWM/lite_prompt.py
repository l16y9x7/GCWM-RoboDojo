"""Small actor contract for the RoboDojo RGB adapter, built from its live API."""

from .arms import FEEDBACK_NOTES, IMAGE_NOTES
from .prompt import _constants, _signatures

ROLE = """\
# Task
Follow the task card safely. Check object outcomes. Preserve completed work.
Use persistent `python` with `robo` and NumPy as `np`. Public episode API and
workspace only. No private state, shell, network or installs.
Group observations.

# Strategy
Plan both hands together. Pair independent moves in move_both if either hand
can finish first safely. Combine transport with preparation or retreat with
the next approach. If paths conflict, shorten one move or take turns.

If needed and allowed, reposition a movable object for reach or visibility,
change hands or use stable support to free a hand.

Stay with a plan while the object advances or evidence rules out options.
Correct small errors locally. If retries stall or undo progress, reassess
the grasp, support or sequence.
With the first plan and on strategy changes, include `strategy_memory`
alongside `code` in the same python call. Never call just to write a note.

# Plan and remember
Before motion, register visible objects and goals.

```python
import harness, inspect
plan, verify = harness.Plan(), harness.Verify()
ids = robo.objects(["object", "target"])
obj, dest = ids["object"], ids["target"]
mid = plan.add_milestone(target="Object at target", refs=[obj, dest])["id"]
plan.set_next(mid)
```

Reuse IDs and nonempty refs. For prerequisites add
`before=mid, critical=False` to plan.add_milestone.
After motion, wait for a new view before observe.
Check the object after release and retreat. For specified gaps, use current
measurements with uncertainty. Report loss with ok=False.

```python
v = verify.check(mid, ok=observed_success, evidence=observed_result_text)
if v["accepted"]:
    plan.set_next(next_id)  # if another goal remains
else:
    print(v)  # stop here and resolve the failed check
```

Use `finish` when all required outcomes hold, including final hand states.
If progress is impossible, use `give_up` with the blocker and a clear home path.

# Observe
RGB only. show queues cam_head, cam_left_wrist or cam_right_wrist.
Measure on delivered originals at robo.state().step using top-left (row, col).
Recheck affected geometry after motion or slip.
For a gap, match the same pair in two views with views[camera]=[tip_rc, surface_rc].
An unknown measurement cannot establish a fit.
Inspect numbered edges or contours in roi=(x0,y0,x1,y1). Compare alternatives with
`robo.measure({"A":[("E1","E2"),("E5","E6")], "B":[("E1","E3"),("E5","E7")]})["alternatives"]`.
Match the same ordered pair across current cameras. Verify identity on RGB. A single
view needs a world plane=dict(point=xyz,normal=n). Estimates are advisory."""


MOTION = """\
# Move
World metres. +x right in the head view, +y away, +z up. Table z=0.765.
xyz is the pad midpoint. Angles in degrees. Pitch 0 level, 90 down. Yaw 0 toward
+y, +90 left. Straight down with zero roll, yaw sets the closing line from +x.
Omit angles to keep orientation. Use path='line' near contact.

Protect full object extents. Plan both hands through release and retreat.
For tight carries use preview_transport before grasping.
Routes contain dict(left=..., right=...) segments. Each side takes move_to arguments
without arm or contact, a gripper command or dict(hold=True). For intended contact
only, add contact=dict(arm=arm, body=body, obstacle=name, start=fraction) to the
segment. body is "gripper" or "payload".

Rank equivalent free-space moves with unchanged grip. If using preview_both,
run the first acceptable move with feasible and predicted_reached in the
same cell. Chain only while `r.reached and not (r.blocked or r.truncated)`.
reached covers arm execution only. Check the object's motion separately.
Stop before contact, on slip or doubt. Report partial progress and failures.
End the cell when you need new images."""

SKILLS = """\
# Skills
Set observable milestones. Combine or switch skills for the same milestone.
For separate goals use
`milestones=dict(left=left_id, right=right_id)` in move_both.

- Slide when the object can stay on its support. Push from the near side or pull
  from the far edge. Keep it protected. Check the sweep with
  `s=robo.preview_layouts(name, [edge_segment], shifts_xy=[(dx,dy)])`. Require
  `1 in s["passing_shift_indices"]` for that shift and preview_both for the hand.
  Once touching, use contact=dict(arm=arm, obstacle=name,
  body="gripper", start=0). Test up to 20 mm level with path="line", fixed wrist
  and robo.KEEP. Check motion.slide for travel and rotation before continuing.
- Grasp with clearance on both sides. For a sized grasp, give the final approach
  grasp=dict(contacts=[p,q], width_mm=w, error_mm=e) with opposing world points.
  w covers the widest span the jaws must clear along the closing axis. e includes
  centring error per side. If blocked, change approach without shrinking w.
  Check both pads straddle the object at grasp depth, then close in place.
- Pick with a short test lift. Check on fresh RGB that the object follows.
  Replace its world box with a TCP-local payload.
- Carry a shared load with move_both and robo.KEEP. Preserve relative hand poses.
- Place on confirmed support. Keep holding if required. Else open in place,
  clear the payload and update the box. Check stability before retreat.
- Hold with `robo.hold` to register existing support while the other hand works.
- Transfer with `robo.transfer` to change hands in stages (open, approach, close,
  release, withdraw). Inspect after close. Give evidence of receiver support at release.
- Insert with `robo.insert` for an axial fit. Register held_tip and match each tip
  to its entrance in two current views after every adjustment. Use views for one
  pair or paired_views for several. Direction points inward. Follow recovery
  if blocked. Keep the checked plan unchanged. Before full release, verify
  seating under reduced grip. Contact alone cannot prove support.
- Home with `robo.home` to return to initial joints while keeping grip commands."""

API_HELP = """\
# Python API
Use inspect.getdoc or inspect.signature for details."""

# Signatures come from the adapter. Keep these one-line descriptions specific to Lite.
API_COMMENTS = {
    "task": "Read the task instruction.",
    "state": "Read both arms at an endpoint.",
    "image": "Load a delivered RGB image into Python.",
    "sim_frames": "Read delivered frames within an action.",
    "show": "Send an original camera view to the model.",
    "artifact": "Read a delivered endpoint image as PNG bytes.",
    "camera_meta": "Read camera calibration at a given step.",
    "demo": "View an official example from another episode.",
    "segment": "Find a 2D mask by description.",
    "edges": "Number straight edges. Filter vertical or horizontal.",
    "contours": "Number outlines. Try ellipse or rectangle.",
    "measure": "Check edge or center spacing in mm. Save one with record=(obj,label).",
    "back_project": "Estimate a world point from one pixel.",
    "locate": "Estimate 3D object geometry from RGB views.",
    "scene": "List registered obstacles and loads.",
    "protect": "Add or update a world collision box.",
    "unprotect": "Remove a registered world box.",
    "payload": "Attach a load box in gripper coordinates.",
    "clear_payload": "Remove the load model after release.",
    "move_to": "Move the pad midpoint. OPEN with entry_gap_mm sets approach clearance.",
    "hold": "Assign or end a supporting grip.",
    "preview_both": "Check one paired move without executing it.",
    "preview_focus": "Label upcoming previews by target and purpose.",
    "preview_history": "Recall prior route checks and blockers.",
    "preview_layouts": "Index 0 is baseline. passing_shift_indices lists feasible shifts from 1.",
    "preview_routes": ("Check 1–4 routes of 1–4 segments. First pass sets selected_index and "
                       "next_move (first segment), else None."),
    "move_both": "Pair arm commands. Use dict(hold=True) to stay still. KEEP needs xyz.",
    "transfer": "Perform one stage of a handoff.",
    "set_gripper": "Open or close in place. With gap_mm or opening, set gripper=robo.OPEN.",
    "wait": "Maintain both arms and grips while time advances.",
    "home": "Return arms to initial joints while maintaining grips.",
    "objects": "Register objects or look up their IDs.",
    "observe": ('Record changes with a delivered camera name and optional pair, '
                'e.g. evidence="cam_head", relation=("near", dest).'),
    "memory": "Read object history or register a measured position.",
    "preview_transport": "Geometry only. held_span_mm is width after closure. Use wider entry_gap_mm on approach.",
    "payload_world": "Attach a load box given in world coordinates.",
    "grasp_check": "Check pads before closure. Confirm the grip after closing.",
    "held_tip": "Register, predict or clear a held tip.",
    "contact_check": "ready checks marks. seating_confirmed is True, False or None (unknown).",
    "contact_view": "Plan a free wrist’s viewpoint without moving.",
    "intrinsics": "Read image dimensions and camera intrinsics.",
    "project": "Map world points to image pixels.",
    "intersect_plane": "Intersect pixel rays with a known plane.",
    "triangulate": "Match a stationary point with [(cam1, rc1, step), (cam2, rc2, step)].",
    "approach_gap": "Measure axial gap, lateral offset and uncertainty.",
    "check_projection": "Compare projected and observed pixels.",
    "inspect_views": "Combine delivered views into a single sheet.",
    "insert": "Preview or insert. total_depth_m is measured from the entrance, never an increment.",
}


def lite_guide(robot_cls: type, *, images: str, feedback: str) -> str:
    signatures = _signatures(robot_cls, "robo", compact=True, include_on_demand=True)
    methods = [f"{sig}  # {API_COMMENTS[name]}" for name, sig in signatures.items()]
    api = "\n".join([*_constants(robot_cls, "robo"), *methods])
    return "\n\n".join((
        ROLE,
        IMAGE_NOTES[images].format(show_examples="robo.show('cam_head')"),
        FEEDBACK_NOTES[feedback],
        MOTION,
        SKILLS,
        API_HELP,
        f"```text\n{api}\n```",
    ))
