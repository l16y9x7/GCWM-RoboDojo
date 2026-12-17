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
Check outcomes after release and retreat. Measure specified gaps. In verify.check use
checks=[dict(measurement_id=g["measurement_id"], min_m=lo, max_m=hi)]
with a current approach_gap result g. max_m alone bounds magnitude.
field="lateral_offset_m" checks transverse error. Report loss with ok=False.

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
  centring error per side. If blocked, try preview_grasps with a measured profile.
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
  if blocked. Check that the fit supports the load before letting go.
- Home with `robo.home` to return to initial joints while keeping grip commands."""

API_HELP = """\
# Python API
Use inspect.getdoc or inspect.signature for details."""

# Signatures come from the adapter. Keep these one-line descriptions specific to Lite.
API_COMMENTS = {
    "task": "Read instructions.",
    "state": "Read both arms.",
    "image": "Read delivered RGB.",
    "sim_frames": "Read in-motion frames.",
    "show": "Queue original RGB.",
    "artifact": "Read endpoint PNG bytes.",
    "camera_meta": "Read camera calibration.",
    "demo": "View an official demo.",
    "segment": "Mask by description.",
    "edges": "Number edges by orientation.",
    "contours": "Number outlines, fit shapes.",
    "measure": "Edge or center spacing (mm). Save via record=(obj,label).",
    "back_project": "Pixel to world point.",
    "locate": "Estimate geometry from RGB.",
    "scene": "List guards and loads.",
    "protect": "Set a world box.",
    "unprotect": "Remove a world box.",
    "payload": "Set gripper-local load box.",
    "clear_payload": "Remove released load.",
    "move_to": "Move pad center. OPEN sets entry_gap_mm.",
    "hold": "Start or end support.",
    "preview_both": "Test one paired move.",
    "preview_focus": "Label upcoming previews.",
    "preview_history": "Recall paths and blockers.",
    "preview_layouts": "Index 0 is baseline. passing_shift_indices lists feasible shifts from 1.",
    "preview_routes": ("Check 1–4 routes of 1–4 segments. First pass sets selected_index and "
                       "next_move (first segment), else None."),
    "move_both": "Pair arm commands. Use dict(hold=True) to stay still. KEEP needs xyz.",
    "transfer": "Run one handoff stage.",
    "set_gripper": "Open or close in place. With gap_mm or opening, set gripper=robo.OPEN.",
    "wait": "Hold arms and grips.",
    "home": "Reset joints, keep grips.",
    "objects": "Register or look up IDs.",
    "observe": ('Record changes with a delivered camera name and optional pair, '
                'e.g. evidence="cam_head", relation=("near", dest).'),
    "memory": "Recall history or record position.",
    "preview_transport": "Geometry only. held_span_mm is width after closure. Use wider entry_gap_mm on approach.",
    "preview_grasps": "Two approach poses, fixed pitch/yaw/roll. profile=dict(center_xyz=p,error_mm=e,radius_mm=r) or size_mm=[depth,width]. Reuse candidates via preview_transport(**c).",
    "payload_world": "Attach a world-space box.",
    "grasp_check": "Check pads before closure. Confirm the grip after closing.",
    "held_tip": "Track a held tip.",
    "contact_check": "Check marks. Release marks are optional. ready alone cannot prove support.",
    "contact_view": "Plan a free wrist’s viewpoint without moving.",
    "intrinsics": "Read camera intrinsics.",
    "project": "World to pixel.",
    "intersect_plane": "Ray to plane.",
    "triangulate": "Match a stationary point with [(cam1, rc1, step), (cam2, rc2, step)].",
    "approach_gap": "Axial gap, offset and uncertainty.",
    "check_projection": "Check pixel residuals.",
    "inspect_views": "Tile delivered views.",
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
