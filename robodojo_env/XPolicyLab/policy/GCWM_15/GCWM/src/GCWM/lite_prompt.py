"""Small actor contract for the RoboDojo RGB adapter, built from its live API."""

from .arms import FEEDBACK_NOTES, IMAGE_NOTES
from .prompt import _constants, _signatures

ROLE = """\
# Task
Follow the card safely. Verify and preserve progress.
Persistent `python`: `robo`, NumPy `np`. Public episode API and workspace only.
No private state, shell, network or installs. Batch observations.

# Strategy
Plan both hands. Use move_both if either hand can finish first safely.
Pair carry/prep or retreat/approach. On conflict shorten or take turns.

If allowed, reposition for reach/view, swap hands or use stable support.

Continue while objects advance or evidence rules out options.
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

Reuse IDs, nonempty refs. Prerequisite: add `before=mid, critical=False` to plan.add_milestone.
plan.set_goal(text)
plan.show() → next_id. compact=True lists.
plan.revise(mid,reason=why,target=text,refs=[obj,dest])
plan.mark(mid,'blocked',note=text) or 'failed' keeps active.
plan.recheck([mid],reason=why) reopens goals.
verify.check_result(mid,r,arm='left') action only.
verify.recent(n=5)

Verify after release using fresh RGB. Prefer clear frames captured during retreat or on the way home.
Consider a separate camera move if those views are inconclusive.
If g=robo.approach_gap(V,axis,step=s) measured, give verify.check
checks=[dict(measurement_id=g["measurement_id"], min_m=lo, max_m=hi)]
max_m alone bounds magnitude. For transverse add field="lateral_offset_m".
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
Observer wrist: frame working tip or held feature AND its target.
step=0 initial, -1 latest. s=robo.state().step. rc=(row,col) from top left.
Recheck after motion or slip. Match V[camera]=[tip_rc,surface_rc] in two views.
XY fit, full outlines A,B: `dict(roi=(x0,y0,x1,y1),shape="circle",z=z,z_error_mm=e)` per plane (m). Also rectangle/silhouette.
`r=robo.measure_candidates([dict(camera=cam,outlines=[A,B],axis=[dx,dy],limits_mm=[lo_mm,hi_mm])],step=s)[0]`
Spacing A→B. Containment: omit axis/limits_mm, B=dict(xy=inner_polygon_m,error_mm=e).
Check height_sensitivity. Centers alone cannot prove fit.
Compare IDs:
`robo.measure({"A":[("E1","E2"),("E5","E6")],"B":pairs})["alternatives"]`.
Check RGB order. Single view needs plane=dict(point=xyz,normal=n). Advisory only."""


MOTION = """\
# Move
World m: +x right in head view, +y away, +z up. Table z=0.765.
xyz=pad midpoint. Degrees: pitch 0 level, 90 down. Yaw 0 along +y, +90 left.
Down at roll 0, yaw sets closing line from +x. Omit angles to keep orientation.
Use path='line' near contact.
Prefer default speed=1.0 for free moves, stable carries and clear retreats, including in helpers.
For precision, slow just the short contact segment. Slow earlier if the load is unstable.

Before pickup plan final pose relative to its destination.
Work back through exit and release to grip (preview_transport).
If blocked try a higher via. Check paths beyond point IK.
Reuse until destination moves or the grip changes.
Right only:
`def seg(p, **kw): return dict(left=dict(hold=True), right=p, **kw)`
Swap for left. Side: move_to args except arm/contact, grip or dict(hold=True).
contact=dict(arm=arm, body=body, obstacle=name, start=fraction).
body="gripper" or "payload".

Batch equivalent free-space moves with unchanged grip. Avoid preview_both loops.
`s=robo.solve_moves(options,execute=True)` runs segment 1 of the first
feasible and predicted_reached in the same cell.
`r=s["motion"]`. If None, inspect s["failure"].
Chain only while `r.reached and not (r.blocked or r.truncated)`.
Stop before contact, on slip or doubt. Track objects.
End the cell when you need new images. Report failures."""

SKILLS = """\
# Skills
Combine for the same milestone. Separate goals: move_both with
`milestones=dict(left=left_id,right=right_id)`.

- Slide on support. Pull by grip or hook a load-bearing edge.
  Check the object follows. On slip regrip or push.
  Protect, check sweep:
  `s=robo.preview_layouts(name, [edge_segment], shifts_xy=[(dx,dy)])`.
  `1 in s["passing_shift_indices"]` for clearance, preview_both for hand.
  On contact: body="gripper", start=0. Level path="line", fixed wrist, robo.KEEP.
  If unsure, consider a ~20 mm trial. Longer strokes are allowed.
  When present, check motion.slide for travel and rotation.
- Grasp with clearance. Optional opposing world points:
  grasp=dict(contacts=[p,q],width_mm=w,error_mm=e). w=widest span,
  e includes centring per side. Fit warnings are advice.
- Pick a stable part for the next move. Try preview_pick across it.
  Check tip_only overlap. Verify follow on test lift in fresh RGB. Swap box for TCP-local payload.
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
    "demo": "Official demo.",
    "segment": "If found use .centroid, .area_px (no mask).",
    "edges": "Number lines: any/vertical/horizontal.",
    "contours": "Number outlines: auto/contour/ellipse/rectangle.",
    "measure": "Edge/center mm. record=(obj,grasp_part) saves for preview_pick.",
    "measure_candidates": ("`[dict(views=V,direction=axis),dict(camera=cam,roi=roi)],step=s` → gap, edges. "
                           "Fresh measured row → held_tip/insert. Marks → contact_check(edges=row). "
                           "evidence_id ≠ measurement_id."),
    "back_project": "Pixel to world.",
    "locate": "RGB geometry.",
    "scene": "Guards and loads.",
    "protect": "World box. Local parts=[dict(center=p,size=d)] keep gaps.",
    "unprotect": "Remove world box.",
    "payload": "Gripper-local box.",
    "clear_payload": "Remove released load.",
    "move_to": "Move pad center. OPEN sets entry_gap_mm.",
    "hold": "Start or end support.",
    "preview_both": "Test paired move.",
    "solve_moves": "move_both dicts, routes or preview_transport kwargs → selected_index (0-based).",
    "preview_focus": "Label previews.",
    "preview_history": "No args: current focus. target spans milestones.",
    "preview_layouts": "0 baseline. Group IDs in a list. arm='left'/'right'/'both'.",
    "preview_routes": "1–4 routes of 1–4 segments. First pass → selected_index, next_move.",
    "move_both": "Pair moves. dict(hold=True) stays still. KEEP needs xyz.",
    "transfer": "One handoff stage.",
    "set_gripper": "In place. gap_mm or opening needs gripper=robo.OPEN.",
    "wait": "Hold arms and grips.",
    "home": "Reset joints. avoid=[(min_xyz,max_xyz)].",
    "objects": "Register IDs. aliases={label:existing_id}.",
    "observe": 'evidence: camera name only. visibility="visible"/"partial"/"hidden", e.g. evidence="cam_head", relation=("near", dest).',
    "memory": "Read pick_history or log position.",
    "preview_transport": ("Geometry only. `name,arm,held_span_mm=closed_mm,approach=[seg(pre),seg(entry)],"
                          "carry=[seg(lift),seg(via),seg(place)],retreat=[seg(back)]`. relative_to=protected goal ID. "
                          "overlay=True predicts view. OPEN wider via entry_gap_mm. retreat=None skips exit."),
    "preview_pick": ("From above/left/right/front/back/bottom. Part axis from +x. Reuse stereo edges or locate "
                     "('body'). Across or x/y/z. candidates[i]=[pre,entry] for move_both."),
    "preview_grasps": ("Two poses, fixed pitch/yaw/roll. "
                       "profile=dict(center_xyz=p,error_mm=e,radius_mm=r) or size_mm=[depth,width]."
                       " Reuse candidates via preview_transport(**c)."),
    "payload_world": "Attach world box.",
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
    "check_projection": "Pixel residuals.",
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
