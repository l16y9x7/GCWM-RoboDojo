"""Read-only transport hypothesis, including the two changes of support."""

from copy import deepcopy

import numpy as np

from ..grasp_geometry import _PAD_HALF_Z_MM, grasp_bounds
from ..gripper import opening_for_gap
from . import robodojo_kinematics as kin
from . import robodojo_tools as tools
from .layout_geometry import attach_pickup, world_payload
from .robodojo_scene import box_axes, solids, uses_local_geometry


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


def _pick_issue(state, arm, pose, box, opening, grasp=None, *, axes=None):
    """Check the assumed held span at the contact locations on the validated entry pads."""
    if opening > tools._opening(state, arm):
        return "held_span_exceeds_gap", "The entry jaws are narrower than the assumed held width."
    gap_mm = tools.joint_gap_mm(opening)
    tcp, axis = kin.tcp(pose), pose[:3, 1]
    limit = np.asarray(box["size"]) / 2 + kin.IK_POS_TOL_M

    def outside(points):
        if "parts" in box:
            shape = box if axes is None else dict(box, axes=axes)
            covered = np.zeros(len(points), dtype=bool)
            for _, frame, (_, half) in solids(shape, padded=False):
                local = (points - frame[:3, 3]) @ frame[:3, :3]
                covered |= np.all(np.abs(local) <= half[0] + kin.IK_POS_TOL_M, axis=1)
            return not covered.all()
        offset = points - box["center"]
        return np.any(abs(offset if axes is None else offset @ axes) > limit)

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
        if outside(marks):
            return "contacts_outside_box", (
                "Measured pad contacts lie outside the protected pickup box. Recheck the marks and box.")
        pads = marks + (np.sign(along) * (gap_mm / 2000) - along)[:, None] * axis
    else:
        # No unique point pair (including contact strips). Keep the original test.
        pads = tcp + np.array([[-1.], [1.]]) * (gap_mm / 2000) * axis
    if outside(pads):
        return "pads_outside_box", "The assumed pad contacts lie outside the protected pickup box."


def _pickup_overlap(name, source, obstacles, hit):
    """Diagnose existing box overlap only. This cannot establish physical contact."""
    other = hit.get("obstacle")
    if other not in obstacles or other == name:
        return ""
    boxes = (source, obstacles[other])
    if any(map(uses_local_geometry, boxes)):
        for padded in (False, True):
            if any(kin._box_gaps(pa, a, pb, b)[0, 0] < -1e-9
                   for _, pa, a in solids(source, padded=padded)
                   for _, pb, b in solids(obstacles[other], padded=padded)):
                mode = "only with padding" if padded else "before padding"
                return f"Pickup boxes {name!r} and {other!r} overlap {mode}. Verify clearance at pickup. "
        return ""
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
    if uses_local_geometry(source):
        placed = dict(source, center=center.tolist(), axes=(rotation @ start_rotation.T).tolist())
        placed.pop("yaw_deg", None)
        return placed
    # Rotate the original world box once. Reboxing the local conservative
    # envelope at every stage would inflate it even at unchanged orientation.
    size = np.abs(rotation @ start_rotation.T) @ source["size"]
    return dict(source, center=center.tolist(), size=size.tolist())


def _grip_envelope(box, axes, pose, grasp, gap, span):
    """Bound width inside the final finger band, without estimating object shape.

    For any two box points under these pads, their transverse separation dz
    cannot exceed the pad width. Bound the closing span dy by
    |dy - a*dz| + |a|*pad_width. Its piecewise-linear upper bound is tightest
    at zero or at one of the three slope breaks. Unlike projecting the entire
    box, this doesn't mistake a long, diagonal object for a very wide grip.
    """
    closing, transverse = (axes.T @ pose[:3, col] for col in (1, 2))
    size = np.asarray(box["size"]) * 1000
    slopes = [0., *(y / z for y, z in zip(closing, transverse, strict=True) if abs(z) > 1e-8)]
    bound = min(abs(closing - a * transverse) @ size + abs(a) * 2 * _PAD_HALF_Z_MM for a in slopes)
    detail = dict(entry_gap_mm=gap, held_span_mm=span, pad_band_bound_mm=round(float(bound), 2),
                  declared_width_mm=grasp["width_mm"] if grasp else None,
                  local_sweep_verified=False)
    if gap < detail["pad_band_bound_mm"]:
        detail["advice"] = (
            "The box bound at the pads exceeds the opening. Check local width across "
            "the finger sweep, including widening near the marks, or compare another section.")
    return detail


def _validate_exchange(follow, giver, receiver, retreat, occupied):
    stages = {k: follow[k] for k in ("approach", "carry", "retreat")}
    _validate(stages, receiver, occupied)
    if follow["mode"] == "transfer":
        # The giver must stay fixed until release. Withdraw without moving
        # the newly loaded receiver. No implicit broad contact exceptions.
        if (any(not leg[giver].get("hold") for leg in stages["approach"])
                or any(not leg[receiver].get("hold") for leg in retreat)
                or stages["approach"][-1][receiver].get("gripper")
                or "xyz" not in retreat[0][giver] or retreat[0][giver].get("gripper")):
            raise ValueError("For direct exchange keep the other hand still. Approach and withdraw with KEEP.")
    elif follow["mode"] != "stage":
        raise ValueError("Expected mode 'stage' or 'transfer'")


def self_contact_error(i, object_name, arm):
    return (f"carry[{i}]: {object_name!r} is now the {arm} payload. "
            "Remove self-contact. For intentional contact name the external surface "
            f"or use '{arm}_payload' with the opposite gripper.")


def _check_transfer_start(state):
    """Do not substitute a commanded pose or a closed gap for missing feedback."""
    for side in kin.ARMS:
        try:
            q = tools._joints(state, side)
            opening = tools._opening(state, side, default=np.nan)
        except (KeyError, TypeError, ValueError, OverflowError):
            q, opening = (), np.nan
        if len(q) != 6 or not np.isfinite(q).all() or not 0 <= opening <= 1:
            raise ValueError(f"Need current {side} joints and gripper opening to preview transfer")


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
    giver_withdraw=None,
    scene,
    loaded_arms=(),
    _corridor_arms=(),
):
    """Project one possible operation without updating any live holds, scene or route."""
    held = giver_withdraw is not None
    occupied = tools._loads(primitives, scene, loaded_arms)
    occupied.update(getattr(primitives, "_uncertain_grips", {}) or {})
    if held:
        if arm not in scene["payloads"]:
            raise ValueError("Register the giver's current payload before planning a transfer")
        if (not isinstance(object_name, str) or not object_name
                or object_name.strip() != object_name
                or object_name in ("table", "left_payload", "right_payload")
                or object_name in scene["obstacles"]):
            raise ValueError("Use an unused name for the released load")
        if next_approach is not None or retreat is None:
            raise ValueError("Plan one held transfer through the receiver's retreat")
        # The giver is already holding the load. Its route starts after projected release.
        occupied.discard(arm)
        follow = dict(mode="transfer", gap_mm=gap_mm, approach=approach,
                      carry=carry, retreat=retreat)
        retreat = giver_withdraw
        stages = {"retreat": retreat}
    else:
        if not isinstance(object_name, str) or object_name not in scene["obstacles"]:
            raise ValueError("Protect the pickup object first")
        opening = opening_for_gap(gap_mm)
        stages = {"approach": approach, "carry": carry}
        if retreat is not None:
            stages["retreat"] = retreat
        elif next_approach is not None:
            raise ValueError("next_approach needs a retreat after the hypothetical release")
        follow = next_approach if isinstance(next_approach, dict) else None
        if next_approach is not None and follow is None:
            stages["next_approach"] = next_approach
    _validate(stages, arm, occupied)

    trial = deepcopy(scene)
    observation = tools._obs(primitives)
    if held:
        _check_transfer_start((observation or {}).get("state"))
    projected = tools._RouteProjection(primitives, observation["state"])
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
    direct = follow is not None and follow["mode"] == "transfer"
    if follow is not None:
        _validate_exchange(follow, arm, other, retreat, occupied)
        report.update(scope="direct_transfer" if direct else "staged_transfer", receiver=other,
                      next_approach_checked=False, receiver_transport_checked=False)
        if held:
            report["scope"] = "held_transfer"

    batch = tools._BATCH_IK.get()
    keys = {}
    if batch and next_approach is None and not held and not _corridor_arms:
        # Prefix ends at the *failed* leg. Other endpoints are interchangeable
        # only after matching both arms, the held span, and the simulated close.
        keys = batch.failures.transport_keys(
            primitives, start_joints, projected, scene, loaded_arms, object_name=object_name,
            arm=arm, gap_mm=gap_mm, approach=approach, carry=carry, retreat=retreat)
        if cached := batch.failures.lookup(primitives, keys):
            return cached

    def stop(stage, index, reason, **details):
        report.pop("pace_option", None)
        # A fit warning on a completed segment did not cause this failure.
        if fit := report.pop("grasp_constraints", None):
            report["entry_fit"] = fit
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
        if keys:
            batch.failures.remember(keys, report)
        return False

    def check(stage, route):
        count = 0
        for i, segment in enumerate(route):
            slides = projected._slides.copy()
            if stage == ("next_approach" if held else "approach") and i and _corridor_arms:
                # The live insertion check needs each segment's predicted start.
                report.setdefault("_segment_starts", []).append(
                    {a: list(tools._joints(projected.state, a)) for a in _corridor_arms}
                )
            # Same checks as _preview_pair, without its single-segment suggestions.
            # A different wrist angle would invalidate the downstream payload.
            handoff = None
            if direct:
                phase = {"next_close": "close", "release": "release"}.get(stage)
                if stage == "next_approach" and i == len(route) - 1:
                    phase = "approach"
                if stage == "retreat" and i == 0:
                    phase = "withdraw"
                if phase:
                    handoff = dict(stage=phase, receiver=other)
            try:
                row = tools._pair(
                    primitives,
                    start_joints,
                    **segment,
                    scene=trial,
                    handoff=handoff,
                    preview=True,
                    projection=projected,
                    loaded_arms=loaded_arms,
                )
            except ValueError as exc:
                contact = segment.get("contact") or {}
                if (stage == "carry" and isinstance(contact, dict)
                        and contact.get("obstacle") == object_name
                        and str(exc) == f"unknown protected object {object_name!r}"):
                    raise ValueError(self_contact_error(i, object_name, arm)) from exc
                raise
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
            if row.get("grasp_constraints"):
                info = row["grasp_constraints"]
                if stage == "approach" and info["arm"] == arm:
                    info["held_span_mm"] = round(float(gap_mm), 3)
                report.setdefault("grasp_constraints", info)
            report["approximate"] |= row["approximate"]
            count += row["paired_targets"]
            report["paired_targets"] += row["paired_targets"]
        report["stages"].append(dict(stage=stage, paired_targets=count))
        return True

    state = projected.state

    def finger_contact(side, target, route):
        contact = dict(arm=side, body="gripper", obstacle=target, start=0.)
        prior = route[-1].get("contact") or {}
        if prior.get("obstacle") == target and prior.get("arm") == side and "part" in prior:
            contact["part"] = prior["part"]
        return contact

    def close(side, peer, grasp_pose, entry, span, box, *, axes=None):
        first = side == arm
        stage = "close" if first else "next_close"
        grasp = entry.get("grasp")
        gap = round(float(tools.joint_gap_mm(tools._opening(state, side))), 3)
        if not first:
            report["receiver_grip"] = _grip_envelope(
                box, axes, grasp_pose, grasp, gap, follow["gap_mm"])
        issue = _pick_issue(state, side, grasp_pose, box, span, grasp, axes=axes)
        if issue:
            code, reason = issue
            info = dict(arm=side, entry_gap_mm=gap, held_span_mm=round(float(tools.joint_gap_mm(span)), 3))
            if grasp:
                grasp_bounds(grasp, kin.tcp(grasp_pose), grasp_pose[:3, :3], diagnostics=info)
            info["code"] = code
            if not tools._lite_mode(primitives):
                return stop(stage, 0, reason, grasp_constraints=info)
            # The assumed held span is a hypothesis. Preserve the full closing
            # sweep, actual collision checks and projected payload below.
            tools._segment_warnings(report, {"grasp_warnings": {side: reason}}, stage)
            report.setdefault("grasp_constraints", info)
        target = object_name if first or not direct else arm + "_payload"
        contact = finger_contact(side, target, approach if first else follow["approach"])
        if not check(stage, [{side: {"gripper": 1}, peer: {"hold": True}, "contact": contact}]):
            return False
        # Check the full closing sweep above, then assume contact stops the jaws.
        joints = {a: tools._joints(state, a) for a in kin.ARMS}
        projected.advance(joints, {side: span, peer: None}, (side,))
        return True

    def release(side, peer, carry_end):
        segment = {side: {"gripper": -1}, peer: {"hold": True}}
        last = carry_end.get("contact") or {}
        if direct and side == arm:
            segment["contact"] = finger_contact(other, arm + "_payload", follow["approach"])
        elif last.get("arm") == side and last.get("body") == "payload":
            segment["contact"] = dict(last, start=0.0)
        return check("release" if side == arm else "next_release", [segment])

    if held:
        load = trial["payloads"][arm]
        # Payload size is in its *own* axes. Rotate from there, never from an
        # axis-aligned envelope re-estimated at the handoff pose.
        source = {k: load[k] for k in ("size", "margin", "axes", "parts") if k in load}
    else:
        source = trial["obstacles"][object_name]
        if not check("approach", approach):
            return report
        pose = kin.fk(arm, tools._joints(state, arm))
        if not close(arm, other, pose, approach[-1][arm], opening, source, axes=box_axes(source)):
            return report
        attach_pickup(trial, dict(name=object_name, arm=arm, xyz=kin.tcp(pose)), pose[:3, :3])
        projected._slides.pop(object_name, None)
        if not check("carry", carry):
            return report
        if retreat is None:
            # The destination can be a staging pose. Do not simulate opening in air.
            return report

    end = kin.fk(arm, tools._joints(state, arm))
    load = trial["payloads"][arm]
    local_axes = np.asarray(load.get("axes", np.eye(3)))
    box = _placed_box(source, load, local_axes.T, end)
    if not direct:
        if not release(arm, other, carry[-1]):
            return report
        trial["payloads"].pop(arm)
        trial["obstacles"][object_name] = box
        report["exchange_box" if follow is not None else "predicted_box"] = box
        if not check("retreat", retreat):
            return report
        if follow is None:
            report["next_approach_checked"] = next_approach is not None
            if next_approach is not None:
                check("next_approach", next_approach)
            return report

    # Reuse the exact projected state, including the giver's retreat and
    # both commanded gaps. Never grant permissions for hypothetical closure.
    report.update(exchange_box=box, next_approach_checked=True)
    if not check("next_approach", follow["approach"]):
        return report
    at_pick = kin.fk(other, tools._joints(state, other))
    axes = end[:3, :3] @ local_axes
    # The exchange AABB is conservative for collision. Do not count a point
    # in an empty corner as grip support or rotate the enlarged AABB again.
    if not close(other, arm, at_pick, follow["approach"][-1][other], opening_for_gap(follow["gap_mm"]),
                 dict(source, center=box["center"]), axes=axes):
        return report
    if direct:
        if not release(arm, other, carry[-1]):
            return report
        trial["payloads"].pop(arm)
        if held:
            # Drop both live support sources only on this hypothetical branch.
            # The simulated receiver payload will carry the load from now on.
            loaded_arms = set(loaded_arms) - {arm}
            projected._holds.pop(arm, None)
    else:
        trial["obstacles"].pop(object_name)
    load = world_payload(box["center"], source["size"], source["margin"], kin.tcp(at_pick),
                         at_pick[:3, :3], source=dict(source, axes=axes))
    trial["payloads"][other] = load
    if direct and not check("retreat", retreat):
        return report
    if not check("next_carry", follow["carry"]) or not release(other, arm, follow["carry"][-1]):
        return report
    final = kin.fk(other, tools._joints(state, other))
    placed = _placed_box(source, trial["payloads"].pop(other), np.asarray(load["axes"]).T, final)
    trial["obstacles"][object_name] = placed
    report["predicted_box"] = placed
    if check("next_retreat", follow["retreat"]):
        report.update(receiver_transport_checked=True,
                      next="Geometry only. Verify pad sweep, retention and support at handover.")
        if direct:
            report["transfer_contact"] = finger_contact(other, arm + "_payload", follow["approach"])
            report["next"] = (
                "Use transfer_contact on robo.transfer close and release only after checking the "
                "approach. Verify receiver support before giver release and update the payload arm "
                "before withdrawal.")
    return report
