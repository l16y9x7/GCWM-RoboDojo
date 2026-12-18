"""Contact geometry for the colour policy, using calibrated RGB and arm poses."""

from dataclasses import dataclass

import numpy as np

from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight
from .preview_search import preview_passed


@dataclass
class InsertionPath:
    entry: np.ndarray
    axis: np.ndarray
    local_tip: np.ndarray
    depth: float
    tolerance: float

    def same_entry(self, other):
        """The observed opening and reference point do not depend on travel depth."""
        return all(np.allclose(a, b, rtol=0, atol=1e-6) for a, b in (
            (self.entry, other.entry), (self.axis, other.axis), (self.local_tip, other.local_tip),
            (self.tolerance, other.tolerance),
        ))

    def same_geometry(self, other):
        return self.same_entry(other) and abs(self.depth - other.depth) <= 1e-6

    def advances(self, wrist, spec):
        """Does the requested tip segment travel inward through the registered opening?"""
        rotation = kin.rot_from_quat(wrist.eef_quat)
        start = np.asarray(wrist.tcp_pos) + rotation @ self.local_tip - self.entry
        if any(spec.get(k) is not None for k in ("pitch", "yaw", "roll")):
            angles = [spec[k] if spec.get(k) is not None else getattr(wrist, k)
                      for k in ("pitch", "yaw", "roll")]
            rotation = kin.orientation(*angles)
        end = np.asarray(spec["xyz"]) + rotation @ self.local_tip - self.entry
        delta = end - start
        gain = float(delta @ self.axis)
        if gain <= 1e-8:
            return False
        # Restrict the segment to the depth of the opening, including its uncertainty.
        depth = float(start @ self.axis)
        first = max(0., (-self.tolerance - depth) / gain)
        last = min(1., (self.depth + self.tolerance - depth) / gain)
        if first > last:
            return False
        lateral = start - depth * self.axis
        drift = delta - gain * self.axis
        drift_sq = float(drift @ drift)
        nearest = np.clip(-(lateral @ drift) / drift_sq, first, last) if drift_sq > 1e-16 else first
        return np.linalg.norm(lateral + nearest * drift) <= self.tolerance


@dataclass
class InsertionCorridor:
    """Keep the requested geometry separate from a validated visual refinement."""

    request: InsertionPath
    measured: InsertionPath | None = None
    step: int | None = None
    entrances: list | None = None
    source_cell: int | None = None

    def advances(self, wrist, spec):
        return self.request.advances(wrist, spec) or (
            self.measured is not None and self.measured.advances(wrist, spec)
        )


def _frames(camera, points):
    rows, cols, depth = camera.project(points)
    return (np.all(depth > 0) and np.all((rows >= 4) & (rows < camera.shape[0] - 4))
            and np.all((cols >= 4) & (cols < camera.shape[1] - 4)))


def view_quality(view, reference, points):
    """Smallest triangulation angle if all landmarks project into both images."""
    if not _frames(view, points) or not _frames(reference, points):
        return 0.
    a, b = points - view.pos, points - reference.pos
    cosine = np.abs((a * b).sum(axis=1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return float(np.degrees(np.arccos(np.clip(cosine, 0, 1))).min())


def observer_pose(robot, arm, points, reference, *, direction=None, tolerance=None,
                  axial_tolerance=None, pixel_error_px=2., history=None, payloads=None):
    from .observation_history import Observation

    state = robot.state()
    wrist = state.arm(arm)
    current = Observation(state, arm, points, direction)
    failed = history.failed_views(current) if history is not None else []
    center = points.mean(axis=0)
    camera = f"cam_{arm}_wrist"
    ref = robot._view(reference, state.step)
    base = dict(feasible=False, camera=camera, step=state.step)
    if failed:
        base["failed_views"] = len(failed)
    precision = None
    pitches, yaws, distances = (30., 60.), (wrist.yaw, -65., 0., 65.), (.20, .28)
    if tolerance is not None:
        from .observer import ViewPrecision, payload_screens_surface, shortlist

        precision = ViewPrecision(points, direction, tolerance, axial_tolerance, pixel_error_px)
        base.update(precision_ok=False, predicted_lateral_error_m=None,
                    predicted_axial_error_m=None, cameras=[])
        fixed = {reference: ref}
        for name in robot.CAMERAS:
            if name not in (camera, reference):
                fixed[name] = robot._view(name, state.step)

        if not _frames(ref, points):
            return dict(base, reason="Reference does not frame every landmark")

        work = "left" if arm == "right" else "right"
        extra = f"cam_{work}_wrist"
        load = (payloads or {}).get(work)
        if (load and extra != reference and extra in fixed and _frames(fixed[extra], points)
                and payload_screens_surface(fixed[extra], state.arm(work), load,
                                            precision.pairs[:, 1], pixel_error_px)):
            del fixed[extra]
            base["occlusion_risk"] = dict(
                camera=extra, reason="Sightline to entry crosses held box.",
                next=f"If all marks are visible, set reference='{extra}'.")

        pitches, distances = (0., 15., 30., 45., 60.), (.14, .20, .28)
        yaws = (-65., -30., 0., 30., 65.)
        if min(abs(wrist.yaw - y) for y in yaws) >= 1.:
            yaws = (*yaws, wrist.yaw)
    def evaluate(view):
        if not precision:
            angle = view_quality(view, ref, points)
            return (-angle, dict(ray_angle_deg=round(angle, 1))) if angle >= 10. else None
        # Keep the reference framed. Another stationary camera may supply the
        # useful baseline when the reference and observing wrist are nearly parallel.
        framed = {name: v for name, v in fixed.items() if view_quality(view, v, points) >= 10.}
        return precision.best(camera, view, framed) if framed else None

    candidates = []
    excluded = False
    # Keep the camera upright, moving around the contact instead of through it.
    for pitch in pitches:
        for yaw in dict.fromkeys(yaws):
            rot = kin.orientation(pitch, yaw, 0.)
            ray = -(rot @ sight.WRIST_MOUNT[:3, :3])[:, 2]
            for distance in distances:
                flange = center - distance * ray - rot @ sight.WRIST_MOUNT[:3, 3]
                view = sight.wrist_view([*flange, *kin.quat_wxyz(rot)])
                priority = current.priority(view, failed)
                if priority is None:
                    excluded = True
                    continue
                evaluation = evaluate(view)
                if evaluation is None:
                    continue
                tcp = flange + kin.TCP_OFFSET * rot[:, 0]
                travel = float(np.linalg.norm(tcp - wrist.tcp_pos))
                spec = dict(xyz=tcp.tolist(), pitch=pitch, yaw=yaw, roll=0., path="line")
                score, report = evaluation
                rank = (score, travel) if precision else score / (1 + 4 * travel)
                ok = report.get("precision_ok", True)
                if failed:
                    rank = not ok, priority, rank
                candidates.append((rank, ok, spec))
    if precision and not candidates and not excluded:
        return dict(base, reason="Insufficient reference framing or parallax for all landmarks")
    candidates.sort(key=lambda item: item[0])
    choices = (shortlist(candidates, arm, state, joint_feedback=getattr(robot, "_joint_feedback", False))
               if precision else candidates[:6])
    best = None
    for _, nominal_ok, spec in choices:
        # Once a reachable fallback exists, only preview candidates expected to meet the target.
        if best and not nominal_ok:
            break
        pair = {side: spec if side == arm else {"hold": True} for side in robot.ARMS}
        plan = robot.preview_both(**pair)
        if not preview_passed(plan):
            continue
        # Check view quality using the wrist pose reached by the plan.
        q = plan["final_joints"][arm]
        flange = kin.fk(arm, q)
        actual = sight.wrist_view([*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])])
        if not plan["paired_targets"] or current.priority(actual, failed) is None:
            excluded = True
            continue
        evaluation = evaluate(actual)
        if evaluation is None:
            continue
        score, report = evaluation
        result = dict(base, feasible=True, move_both=pair, planned_steps=plan["paired_targets"])
        result.update(report)
        if not precision or result["precision_ok"] or not nominal_ok:
            best = score, result, actual
            break
        if best is None or score < best[0]:
            best = score, result, actual
    if best:
        _, result, actual = best
        if precision and not result["precision_ok"]:
            # Preserve the path diagnosis without offering a move that misses
            # its measurement goal or recording it as an observation attempt.
            result.pop("move_both")
            return result
        if history is not None:
            history.remember(current, actual)
        return result
    if excluded or failed:
        return dict(base, reason="No new reachable viewpoint after excluding current and failed "
                    "poses. Keep the working pose. Use current views or change the reference camera.")
    return dict(base, reason="No feasible view among the shortlisted wrist paths")


def pair_alignment(measurements, tolerance):
    """Check all lateral fits. The reference tip has a separate depth check."""
    from .geometry import indistinguishable_features

    pairs = []
    landmarks = []
    for index, measurement in enumerate(measurements):
        pair = dict(index=index, aligned=False)
        pairs.append(pair)
        # A gap within axial uncertainty still has a usable lateral fit at the mouth.
        # Weak parallax, bad pixel matches and stale steps return no position bound.
        pair.update(alignment_diagnosis(measurement, tolerance))
        if pair["alignment"] == "unknown":
            continue
        tip, surface = measurement.get("tip_xyz"), measurement.get("surface_xyz")
        position_error = measurement.get("position_error_m")
        bounds = np.asarray(measurement.get("position_errors_m"))
        if (np.shape(tip) != (3,) or np.shape(surface) != (3,) or bounds.shape != (2,)
                or position_error is None or not np.isfinite(position_error) or position_error < 0
                or not np.isfinite([tip, surface]).all() or not np.isfinite(bounds).all()
                or np.any(bounds < 0)):
            pair.update(_unresolved("Unresolved landmark geometry"))
            continue
        points = np.array([tip, surface])
        pair.update(aligned=pair["alignment"] == "aligned",
                    lateral_offset_m=measurement["lateral_offset_m"],
                    lateral_error_m=measurement.get("lateral_error_m", position_error),
                    position_error_m=position_error)
        for other, locations, errors in landmarks:
            # The model must mark a distinct physical feature and entrance for each pair.
            unresolved = indistinguishable_features(points, bounds, locations, errors)
            if np.any(unresolved):
                feature = "tips" if unresolved[0] else "entrances"
                reason = (f"Indistinguishable {feature} in pairs "
                          f"{other['index'] + 1} and {index + 1}")
                for affected in (other, pair):
                    affected.update(aligned=False, alignment="uncertain", reason=reason,
                                    next_action="Mark distinct features from another view.")
        landmarks.append((pair, points, bounds))
    if not pairs:
        return dict(aligned=False, pairs=pairs, **_unresolved("Supply all tip/entrance pairs"))
    # Resolve missing or ambiguous evidence before proposing any physical adjustment.
    for status in ("unknown", "uncertain", "offset"):
        for pair in pairs:
            if pair["alignment"] != status:
                continue
            reason = f"Pair {pair['index'] + 1}: {pair['reason']}"
            return dict(aligned=False, alignment=status, pairs=pairs, reason=reason,
                        next_action=pair["next_action"])
    return dict(aligned=True, alignment="aligned", pairs=pairs)


def _unresolved(reason):
    return dict(alignment="unknown", reason=reason,
                next_action="Hold the working pose. Mark the same features in two clear views.")


def alignment_diagnosis(measurement, tolerance, *, depth=None) -> dict:
    """Classify lateral clearance and, for a reference stroke, resolve depth separately."""
    if measurement.get("provenance") == "projection":
        return _unresolved(measurement["reason"])
    drift = measurement.get("lateral_offset_m")
    error = measurement.get("lateral_error_m", measurement.get("position_error_m"))
    if drift is None or error is None:
        return _unresolved(measurement.get("reason") or "Unresolved landmarks")
    if not np.isfinite([drift, error, tolerance]).all() or min(drift, error) < 0 or tolerance <= 0:
        return _unresolved("Invalid lateral measurement or tolerance")
    if depth is not None:
        axial, gap = measurement.get("error_m"), measurement.get("gap_m")
        if (axial is None or gap is None or not np.isfinite([depth, axial, gap]).all()
                or axial < 0 or depth <= 0):
            return _unresolved("Missing or invalid depth measurement")
        if depth <= axial or depth + gap <= axial:
            reason = ("Requested depth is within axial uncertainty" if depth <= axial else
                      "Remaining travel to target depth is too small to verify")
            return dict(alignment="uncertain", reason=reason,
                         next_action="Hold the working pose. Confirm depth from another view.")
    if drift + error <= tolerance:
        return dict(alignment="aligned")
    if drift - error > tolerance:
        return dict(alignment="offset", reason="Lateral offset exceeds tolerance",
                    next_action="Realign in free space and remeasure.")
    return dict(alignment="uncertain", reason="Lateral uncertainty overlaps the tolerance",
                next_action="Hold the working pose. Remeasure from current views.")


SLIPPED_TIP = ("Tip moved relative to the gripper. Stabilize the grasp and remeasure "
               "with held_tip in two current views")


def alignment_action(measurement, predicted, entry, axis, tolerance, previous, *, paired=False,
                     depth=None, gaps=()):
    """One feedback action per observed endpoint. Do not move sideways in contact."""
    if (measurement.get("position_error_m") is None
            or np.shape(measurement.get("tip_xyz")) != (3,)
            or np.shape(measurement.get("surface_xyz")) != (3,)):
        return "stop", measurement.get("reason") or "Unresolved landmarks"
    tip = np.asarray(measurement["tip_xyz"])
    centre = np.asarray(measurement["surface_xyz"])
    error = measurement["position_error_m"]
    if not np.isfinite(error) or error < 0:
        return "stop", "Unresolved landmark geometry"
    if np.linalg.norm(tip - predicted) > tolerance + error:
        return "stop", SLIPPED_TIP
    if np.linalg.norm(centre - entry) > tolerance + error:
        return "stop", "Entrance moved or the selected landmark changed"
    delta = centre - tip
    gap = float(delta @ axis)
    sideways = delta - gap * axis
    drift = float(np.linalg.norm(sideways))
    # Older observations expose only a 3D bound. It bounds both projections.
    lateral_error = measurement.get("lateral_error_m", error)
    axial_error = measurement.get("error_m", error)
    diagnosis = alignment_diagnosis(
        dict(lateral_offset_m=drift, lateral_error_m=lateral_error, gap_m=gap, error_m=axial_error),
        tolerance, depth=depth,
    )
    if diagnosis["alignment"] in ("unknown", "uncertain"):
        return "stop", diagnosis["reason"]
    if depth is None and not paired and axial_error >= tolerance:
        return "stop", "Supply target depth to resolve axial uncertainty"
    if previous:
        if previous["phase"] == "advance":
            if not previous.get("reached") or measurement["step"] <= previous["step"]:
                return "stop", "Inspect the previous stroke and remeasure at a new endpoint"
            if depth is None or depth <= previous["depth"]:
                return "stop", "Use a deeper absolute target measured from the entrance"
            if gap + axial_error >= 0 or abs(gap + previous["depth"]) > tolerance + axial_error:
                return "stop", "Confirm the previous insertion depth from fresh views"
            if not gaps or len(gaps) != len(previous["gaps"]) or any(
                before - after <= error_before + error_after
                for (before, error_before), (after, error_after)
                in zip(previous["gaps"], gaps, strict=True)
            ):
                return "stop", "Remeasure inward progress at every contact before advancing"
            if diagnosis["alignment"] != "aligned":
                return "stop", "Lost alignment after entry. Check the grasp before withdrawing"
        if previous["phase"] == "retreat" and gap <= previous["gap"] + axial_error:
            return "stop", "Withdrawal made no measurable progress"
        if previous["phase"] == "align" and drift >= previous["drift"] - lateral_error:
            return "stop", "Lateral correction made no measurable progress"
    if diagnosis["alignment"] == "aligned":
        return "advance", None
    if paired:
        return "stop", "Realign all pairs outside the entrance"
    if lateral_error > tolerance:
        return "stop", "Improve the view before correcting the lateral offset"
    if drift > 5 * tolerance:
        return "stop", "Lateral offset is too large for a local correction"
    if previous and previous["count"] >= 2:
        return "stop", "Local correction budget spent"
    clearance = 3 * tolerance + axial_error
    if gap < clearance:
        if clearance - gap > 5 * tolerance:
            return "stop", "Too far inside for a local withdrawal"
        return "retreat", -(clearance - gap + axial_error) * axis
    return "align", sideways
