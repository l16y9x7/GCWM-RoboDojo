"""Read-only transport hypothesis, including the two changes of support."""

from copy import deepcopy

import numpy as np

from ..grasp_geometry import grasp_bounds
from ..gripper import opening_for_gap
from . import robodojo_kinematics as kin
from . import robodojo_tools as tools
from .layout_geometry import attach_pickup


def _validate(stages, arm, occupied):
    if arm not in kin.ARMS:
        raise ValueError("Use left or right for the carrying arm")
    if arm in occupied:
        raise ValueError("The pickup arm is occupied or unconfirmed")
    other = "left" if arm == "right" else "right"
    for stage, route in stages.items():
        if not isinstance(route, tuple | list) or not 1 <= len(route) <= 4:
            raise ValueError(f"{stage} requires 1 to 4 segments")
        # After release and retreat the carrying hand can approach again.
        # Preserve the occupancy check on the other arm for paired endpoints.
        side = other if stage == "next_approach" and "xyz" in route[-1][other] else arm
        if side in occupied:
            raise ValueError("The next pickup arm is occupied or unconfirmed")
        if "xyz" not in route[-1][side]:
            raise ValueError(f"End {stage} with a {side} pose")
        for segment in route:
            for a in kin.ARMS:
                spec = segment[a]
                if spec.get("gripper") == 1:
                    raise ValueError("The preview inserts the assumed closure and release in place")
                if spec.get("gripper") and (a in occupied or (stage == "carry" and a == arm)):
                    raise ValueError("Keep the opening fixed on a loaded arm")


def _pick_issue(state, arm, pose, box, opening, grasp=None):
    """Check the assumed held span at the contact locations on the validated entry pads."""
    if opening > tools._opening(state, arm):
        return "held_span_exceeds_gap", "The entry jaws are narrower than the assumed held width."
    gap_mm = tools.joint_gap_mm(opening)
    tcp, axis = kin.tcp(pose), pose[:3, 1]
    limit = np.asarray(box["size"]) / 2 + kin.IK_POS_TOL_M
    if grasp is not None and "surface_mm" not in grasp:
        # _pair checked the final FK pose, entry gap, depth and transverse
        # support. Preserve depth and height when projecting onto the pad faces.
        marks = np.asarray(grasp["contacts"], dtype=float)
        along = (marks - tcp) @ axis
        span = abs(along[1] - along[0]) * 1000
        error = 2 * grasp["error_mm"]
        if abs(span - gap_mm) > error + 1e-8:
            return "held_span_mismatch", (
                f"held_span_mm={gap_mm:.2f} conflicts with pad contacts spanning "
                f"{span:.2f} ± {error:.2f} mm along the closing axis. "
                "Use the expected held span. Set the wider entry gap via "
                "entry_gap_mm on the approach.")
        if np.any(abs(marks - box["center"]) > limit):
            return "contacts_outside_box", (
                "Measured pad contacts lie outside the protected pickup box. Recheck the marks and box.")
        pads = marks + (np.sign(along) * (gap_mm / 2000) - along)[:, None] * axis
    else:
        # No unique point pair (including contact strips). Keep the original test.
        pads = tcp + np.array([[-1.], [1.]]) * (gap_mm / 2000) * axis
    if np.any(abs(pads - box["center"]) > limit):
        return "pads_outside_box", "The assumed pad contacts lie outside the protected pickup box."


def _pickup_overlap(name, source, obstacles, hit):
    """Diagnose existing box overlap only. This cannot establish physical contact."""
    other = hit.get("obstacle")
    if other not in obstacles or other == name:
        return ""
    boxes = (source, obstacles[other])
    centers = np.array([b["center"] for b in boxes])
    half = np.array([b["size"] for b in boxes]) / 2

    def overlap(h):
        return (centers + h).min(axis=0) - (centers - h).max(axis=0)

    common = overlap(half)
    if common.min() > 1e-9:
        dims = (common * 1000).round(2).tolist()
        return f"Pickup boxes {name!r} and {other!r} already overlap by {dims} mm XYZ before padding. Recheck both bounds. "
    if overlap(half + np.array([b["margin"] for b in boxes])[:, None]).min() > 1e-9:
        return f"Pickup boxes {name!r} and {other!r} overlap only with padding. Verify clearance at pickup. "
    return ""


def _placed_box(source, load, start_rotation, end_pose):
    rotation = end_pose[:3, :3]
    center = kin.tcp(end_pose) + rotation @ load["offset"]
    # Rotate the original world box once. Reboxing the local conservative
    # envelope at every stage would inflate it even at unchanged orientation.
    size = np.abs(rotation @ start_rotation.T) @ source["size"]
    return dict(source, center=center.tolist(), size=size.tolist())


def preview_transport(
    primitives,
    start_joints,
    *,
    object_name,
    arm,
    gap_mm,
    approach,
    carry,
    retreat=None,
    next_approach=None,
    scene,
    loaded_arms=(),
    _corridor_arms=(),
):
    """Project one possible operation without updating any live holds, scene or route."""
    if not isinstance(object_name, str) or object_name not in scene["obstacles"]:
        raise ValueError("Protect the pickup object first")
    opening = opening_for_gap(gap_mm)
    stages = {"approach": approach, "carry": carry}
    if retreat is not None:
        stages["retreat"] = retreat
    elif next_approach is not None:
        raise ValueError("next_approach needs a retreat after the hypothetical release")
    if next_approach is not None:
        stages["next_approach"] = next_approach
    occupied = tools._loads(primitives, scene, loaded_arms)
    occupied.update(getattr(primitives, "_uncertain_grips", {}) or {})
    _validate(stages, arm, occupied)

    trial = deepcopy(scene)
    source = trial["obstacles"][object_name]
    projected = tools._RouteProjection(primitives, tools._obs(primitives)["state"])
    report = dict(
        geometry_only=True,
        grasp_verified=False,
        support_verified=False,
        feasible=True,
        predicted_reached=True,
        approximate=False,
        paired_targets=0,
        stages=[],
    )
    if retreat is None:
        report.update(scope="through_carry", release_checked=False, retreat_checked=False)
    other = "left" if arm == "right" else "right"

    def stop(stage, index, reason, **details):
        info = details.get("grasp_constraints")
        if info and info["arm"] == arm and stage in ("approach", "close"):
            info["held_span_mm"] = round(float(gap_mm), 3)
        report.update(
            feasible=False,
            predicted_reached=False,
            failed_stage=stage,
            failed_segment=index,
            reason=reason,
            **details,
        )
        return False

    def check(stage, route):
        count = 0
        for i, segment in enumerate(route):
            slides = projected._slides.copy()
            if stage == "approach" and i and _corridor_arms:
                # The live insertion check needs each segment's predicted start.
                report.setdefault("_segment_starts", []).append(
                    {a: list(tools._joints(projected.state, a)) for a in _corridor_arms}
                )
            # Same checks as _preview_pair, without its single-segment suggestions.
            # A different wrist angle would invalidate the downstream payload.
            row = tools._pair(
                primitives,
                start_joints,
                **segment,
                scene=trial,
                handoff=None,
                preview=True,
                projection=projected,
                loaded_arms=loaded_arms,
            )
            if not (row["feasible"] and row["predicted_reached"]):
                detail = {k: row[k] for k in ("collision", "left", "right", "grasp_constraints") if k in row}
                reason = row["reason"]
                hit = row.get("collision") or {}
                if (stage == "carry" and i == 0 and hit.get("path_progress") == 0
                        and hit.get("arm") == arm and hit.get("body") == "payload"
                        and hit.get("obstacle") != "table"):
                    reason = _pickup_overlap(object_name, source, trial["obstacles"], hit) + reason
                if (stage == "carry" and i == 0 and not segment.get("contact")
                        and hit.get("arm") == arm and hit.get("body") == "payload"
                        and hit.get("obstacle") == "table" and hit.get("path_progress") == 0
                        and "xyz" in segment[arm] and segment[arm]["xyz"][2] > kin.tcp(pose)[2]
                        and abs(source["center"][2] - source["size"][2] / 2 - kin.TABLE_Z)
                        <= kin.IK_POS_TOL_M):
                    reason += (" Check the starting support and payload bounds. If lifting straight off "
                               "the table, declare payload/table contact from start=0 on that lift only.")
                return stop(stage, i, reason, **detail)
            if any(value is not slides.get(key) for key, value in projected._slides.items()):
                return stop(stage, i, "A sliding object would change the assumed scene.")
            tools._segment_warnings(report, row, f"{stage} {i}")
            report["approximate"] |= row["approximate"]
            count += row["paired_targets"]
            report["paired_targets"] += row["paired_targets"]
        report["stages"].append(dict(stage=stage, paired_targets=count))
        return True

    if not check("approach", approach):
        return report
    state = projected.state
    pose = kin.fk(arm, tools._joints(state, arm))
    grasp = approach[-1][arm].get("grasp")
    issue = _pick_issue(state, arm, pose, source, opening, grasp)
    if issue:
        code, reason = issue
        info = dict(arm=arm, entry_gap_mm=round(float(tools.joint_gap_mm(tools._opening(state, arm))), 3))
        if grasp:
            grasp_bounds(grasp, kin.tcp(pose), pose[:3, :3], diagnostics=info)
        info["code"] = code
        stop("close", 0, reason, grasp_constraints=info)
        return report
    contact = dict(arm=arm, body="gripper", obstacle=object_name, start=0.0)
    close = {arm: {"gripper": 1}, other: {"hold": True}, "contact": contact}
    if not check("close", [close]):
        return report
    # Check the full closing sweep above, then assume contact stops the jaws.
    joints = {a: tools._joints(state, a) for a in kin.ARMS}
    projected.advance(joints, {arm: opening, other: None}, (arm,))
    attach_pickup(trial, dict(name=object_name, arm=arm, xyz=kin.tcp(pose)), pose[:3, :3])
    projected._slides.pop(object_name, None)
    if not check("carry", carry):
        return report
    if retreat is None:
        # The destination can be a staging pose. Do not simulate opening in air.
        return report

    release = {arm: {"gripper": -1}, other: {"hold": True}}
    last = carry[-1].get("contact") or {}
    if last.get("arm") == arm and last.get("body") == "payload":
        release["contact"] = dict(last, start=0.0)
    if not check("release", [release]):
        return report
    end = kin.fk(arm, tools._joints(state, arm))
    box = _placed_box(source, trial["payloads"].pop(arm), pose[:3, :3], end)
    trial["obstacles"][object_name] = box
    report["predicted_box"] = box
    if check("retreat", retreat):
        report["next_approach_checked"] = next_approach is not None
        if next_approach is not None:
            check("next_approach", next_approach)
    return report
