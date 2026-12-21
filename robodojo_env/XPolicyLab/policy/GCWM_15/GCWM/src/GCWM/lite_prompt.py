"""Small actor contract for the RoboDojo RGB adapter, built from its live API."""

from .arms import FEEDBACK_NOTES, IMAGE_NOTES
from .prompt import _constants, _signatures

ROLE = """\
# Task
Follow the card safely. Verify and preserve progress.
Persistent `python`: `robo`, NumPy `np`. Public episode API and workspace only.
No private state, shell, network or installs. Batch observations.

# Strategy
Plan both hands. Pair independent moves in move_both if either hand
can finish first safely. Pair carry with preparation, retreat with approach.
On conflict shorten one move or take turns.

If allowed, reposition for reach/view, swap hands or use stable support.

Persist while the object advances or evidence rules out options.
Correct small errors locally. If retries stall or undo progress, rethink grasp, support or sequence.
Plan/change: send `strategy_memory` alongside `code`.
Never call just to write a note.

# Plan and remember
```python
import harness, inspect
plan, verify = harness.Plan(), harness.Verify()
ids = robo.objects(["object", "target"])
obj, dest = ids["object"], ids["target"]
mid = plan.add_milestone(target="Object at target", refs=[obj, dest])["id"]
plan.set_next(mid)
```

Reuse IDs and nonempty refs. Prerequisite: add `before=mid, critical=False` to plan.add_milestone.
Optional:
plan.set_goal(text)
plan.show() → next_id. compact=True lists.
plan.revise(mid,reason=why,target=text,refs=[obj,dest])
plan.mark(mid,'blocked',note=text) or 'failed' keeps active.
plan.recheck([mid],reason=why) reopens goals.
verify.check_result(mid,r,arm='left') action only, arm optional.
verify.recent(n=5) latest checks.

Verify from fresh RGB after release and retreat.
Point gaps: g=robo.approach_gap(V,axis,step=s). If measured, pass verify.check
checks=[dict(measurement_id=g["measurement_id"], min_m=lo, max_m=hi)]
max_m alone bounds magnitude. Add field="lateral_offset_m" inside dict for transverse error.
Report loss with ok=False.

```python
v = verify.check(mid, ok=observed_success, evidence=observed_result_text)
if v["accepted"]: plan.set_next(next_id)  # if any
else: print(v)  # resolve first
```

`finish`: goals and hand states. `give_up`: blocker, tries home.

# Observe
RGB only: cam_head, cam_left_wrist, cam_right_wrist.
SAM3 `segment`, `locate`: visible color and shape. Omit position words. `locate(id)` uses registered name.
Observer wrist: frame the working tip or held feature AND its target together to judge contact.
step=0 initial, -1 latest. s=robo.state().step. rc=(row,col) from top left.
Recheck after motion or slip. Match V[camera]=[tip_rc,surface_rc] in two views.
Verify XY gaps/fit with full outlines. A,B: `dict(roi=(x0,y0,x1,y1),shape="circle",z=z,z_error_mm=e)` per plane (m). Also rectangle/silhouette.
`r=robo.measure_candidates([dict(camera=cam,outlines=[A,B],axis=[dx,dy],limits_mm=[lo_mm,hi_mm])],step=s)[0]`
Read spacing A→B. For containment omit axis/limits_mm, B=dict(xy=inner_polygon_m,error_mm=e).
Check height_sensitivity. Unknown or center alone cannot prove fit.
Compare IDs:
`robo.measure({"A":[("E1","E2"),("E5","E6")],"B":pairs})["alternatives"]`.
Check RGB order. Single view needs plane=dict(point=xyz,normal=n). Advisory only."""


MOTION = """\
# Move
World m: +x right in head view, +y away, +z up. Table z=0.765.
xyz=pad midpoint. Degrees: pitch 0 level, 90 down. Yaw 0 along +y, +90 left.
Down at roll 0, yaw sets closing line from +x. Omit angles to keep orientation.
Use path='line' near contact.

Before pickup, choose the object's final pose relative to its destination.
Plan back from release and exit to a workable grasp (preview_transport).
If blocked, check a raised transit waypoint. Point IK alone does not validate a path.
Reuse until the destination moves or the grip changes, then replan.
Paired segments, right only:
`def seg(p, **kw): return dict(left=dict(hold=True), right=p, **kw)`
Swap for left. Sides take move_to args except arm/contact,
grip or dict(hold=True). Intended contact:
contact=dict(arm=arm, body=body, obstacle=name, start=fraction).
body="gripper" or "payload".

Batch equivalent free-space moves with unchanged grip. Avoid preview_both loops.
`s=robo.solve_moves(options,execute=True)` runs segment 1 of the first
feasible and predicted_reached in the same cell.
`r=s["motion"]`. If None, inspect s["failure"].
Chain only while `r.reached and not (r.blocked or r.truncated)`.
Stop before contact, on slip or doubt. Track the object.
End the cell when you need new images. Report failures."""

SKILLS = """\
# Skills
Combine for the same milestone. Separate goals: move_both with
`milestones=dict(left=left_id,right=right_id)`.

- Slide on support. Pull with a firm grip or hook a load-bearing edge.
  Check the object follows. If it slips, change contact or push from behind.
  Protect and check sweep:
  `s=robo.preview_layouts(name, [edge_segment], shifts_xy=[(dx,dy)])`.
  `1 in s["passing_shift_indices"]` for clearance, preview_both for hand.
  On contact: body="gripper", start=0. Level path="line", fixed wrist, robo.KEEP.
  If unsure, consider a ~20 mm trial. Longer strokes are allowed.
  When present, check motion.slide for travel and rotation.
- Grasp with room on both sides. Optional opposing world points:
  grasp=dict(contacts=[p,q],width_mm=w,error_mm=e). w covers widest span,
  e includes centring error per side. Fit warnings are advice.
- Pick with a test lift. Verify object follows in fresh RGB. Swap world box for TCP-local payload.
- Carry shared loads via move_both and robo.KEEP. Preserve relative hand poses.
- Place on support. Open in place, clear payload, update box. Check stability before retreat.
- Hold via `robo.hold`.
- Transfer via `robo.transfer` (open, approach, close, release, withdraw).
  Inspect receiver support before release.
- Insert via `robo.insert`. Register held_tip for correction.
  Match tips to entrances: paired_views={label:V,...}.
  Uncertain fit can still advance. Check support before release.
- Home via `robo.home` preserves grip."""

API_HELP = """\
# Python API
feasible = route available. predicted_reached = within tolerance.
inspect.getdoc(method). help is disabled."""

# Signatures come from the adapter. Keep these one-line descriptions specific to Lite.
API_COMMENTS = {
    "task": "Instructions.",
    "state": "Both arm states.",
    "image": "Delivered RGB.",
    "sim_frames": "In-motion frames.",
    "show": "Queue original RGB.",
    "artifact": "Endpoint PNG bytes.",
    "camera_meta": "Camera geometry.",
    "demo": "View an official demo.",
    "segment": "If found use .centroid, .area_px (no mask).",
    "edges": "Number lines: any/vertical/horizontal.",
    "contours": "Number outlines: auto/contour/ellipse/rectangle.",
    "measure": "Edge/center mm. record=(obj,label) saves.",
    "measure_candidates": ("`[dict(views=V,direction=axis),dict(camera=cam,roi=roi)],step=s` → gap, edges. "
                           "Fresh measured row → held_tip/insert. Marks → contact_check(edges=row). "
                           "evidence_id ≠ measurement_id."),
    "back_project": "Pixel to world point.",
    "locate": "Estimate geometry from RGB.",
    "scene": "List guards and loads.",
    "protect": "World box. Local parts=[dict(center=p,size=d)] preserve gaps.",
    "unprotect": "Remove a world box.",
    "payload": "Set gripper-local load box.",
    "clear_payload": "Remove released load.",
    "move_to": "Move pad center. OPEN sets entry_gap_mm.",
    "hold": "Start or end support.",
    "preview_both": "Test one paired move.",
    "solve_moves": "move_both dicts, routes or preview_transport kwargs → selected_index (0-based).",
    "preview_focus": "Label previews.",
    "preview_history": "No args: current focus. target spans milestones.",
    "preview_layouts": "0 baseline. Group IDs in a list. arm='left'/'right'/'both'.",
    "preview_routes": "1–4 routes of 1–4 segments. First pass → selected_index, next_move.",
    "move_both": "Pair moves. dict(hold=True) stays still. KEEP needs xyz.",
    "transfer": "Run one handoff stage.",
    "set_gripper": "In place. gap_mm or opening needs gripper=robo.OPEN.",
    "wait": "Hold arms and grips.",
    "home": "Reset joints. avoid=[(min_xyz,max_xyz)].",
    "objects": "Register IDs. aliases={label:existing_id}.",
    "observe": 'evidence: camera name only. visibility="visible"/"partial"/"hidden", e.g. evidence="cam_head", relation=("near", dest).',
    "memory": "Recall history or record position.",
    "preview_transport": ("Geometry only. `name,arm,held_span_mm=closed_mm,approach=[seg(pre),seg(entry)],"
                          "carry=[seg(lift),seg(via),seg(place)],retreat=[seg(back)]`. relative_to=protected goal ID tracks placement. "
                          "overlay=True for predicted view. OPEN wider via entry_gap_mm. "
                          "retreat=None ends at carry."),
    "preview_grasps": ("Two poses, fixed pitch/yaw/roll. "
                       "profile=dict(center_xyz=p,error_mm=e,radius_mm=r) or size_mm=[depth,width]."
                       " Reuse candidates via preview_transport(**c)."),
    "payload_world": "Attach a world-space box.",
    "grasp_check": "Optional pad check. post_close is read-only. Verify by test lift.",
    "held_tip": "Register `arm,{c:v[0] for c,v in V.items()},step=s` → status='measured'.",
    "contact_check": ("`arm,'insert',camera=cam,edges=dict(rim=rc),step=s`. "
                      "'release' marks optional. "
                      "status='ready' alone cannot prove support."),
    "contact_view": "Frame tip and target with free wrist.",
    "intrinsics": "Intrinsics.",
    "project": "World to rc.",
    "intersect_plane": "Ray–plane hit.",
    "triangulate": "Stationary points [(cam1, rc1, step), (cam2, rc2, step)].",
    "approach_gap": "`V,axis,step=s` → gap_m ± error_m, lateral_delta_xyz when measured.",
    "check_projection": "Check pixel residuals.",
    "inspect_views": "Tile `[dict(camera=cam,step=s,bbox=roi,marks=[rc])]` → shown.",
    "insert": ("`entry_xyz,inward,total_depth_m=d,arm=arm,use_held_tip=True,"
               "views=V,step=s,preview=True`. "
               "d from entrance, never an increment."),
}


def lite_guide(robot_cls: type, *, images: str, feedback: str) -> str:
    signatures = _signatures(robot_cls, "robo", compact=True, include_on_demand=True)
    methods = [f"{sig}  # {API_COMMENTS[name]}" for name, sig in signatures.items()]
    api = "\n".join([*_constants(robot_cls, "robo"), *methods])
    image_note = (
        "Overview: head left, wrists L/R upper/lower right. sim frame = sim_step.\n"
        "Failure/slip: ≤6 ordered views, possible L/R openings. When did it slip?"
        if images == "on-sim-step" else IMAGE_NOTES[images].format(show_examples="robo.show('cam_head')")
    )
    feedback_note = (
        "Python: stdout, errors, last expression/action. motion.arms: tcp_xyz (m), "
        "opening (0–1). Read motion_pause.reason."
        if feedback == "pure" else FEEDBACK_NOTES[feedback]
    )
    return "\n\n".join((
        ROLE,
        image_note,
        feedback_note,
        MOTION,
        SKILLS,
        API_HELP,
        f"```text\n{api}\n```",
    ))
