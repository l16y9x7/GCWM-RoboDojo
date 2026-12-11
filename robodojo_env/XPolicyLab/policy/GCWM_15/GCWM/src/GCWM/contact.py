"""Contact geometry for the colour policy, using calibrated RGB and arm poses."""

import numpy as np

from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight


def view_quality(view, reference, points):
    """Smallest triangulation angle if all landmarks project into both images."""
    for camera in (view, reference):
        rows, cols, depth = camera.project(points)
        if np.any(depth <= 0) or np.any(rows < 4) or np.any(cols < 4):
            return 0.
        if np.any(rows >= camera.shape[0] - 4) or np.any(cols >= camera.shape[1] - 4):
            return 0.
    a, b = points - view.pos, points - reference.pos
    cosine = np.abs((a * b).sum(axis=1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return float(np.degrees(np.arccos(np.clip(cosine, 0, 1))).min())


def observer_pose(robot, arm, points, reference):
    state = robot.state()
    wrist = state.arm(arm)
    center = points.mean(axis=0)
    camera = f"cam_{arm}_wrist"
    ref = robot._view(reference, state.step)
    candidates = []
    # Keep the camera upright, moving around the contact instead of through it.
    for pitch in (30., 60.):
        for yaw in dict.fromkeys((wrist.yaw, -65., 0., 65.)):
            rot = kin.orientation(pitch, yaw, 0.)
            ray = -(rot @ sight.WRIST_MOUNT[:3, :3])[:, 2]
            for distance in (.20, .28):
                flange = center - distance * ray - rot @ sight.WRIST_MOUNT[:3, 3]
                view = sight.wrist_view([*flange, *kin.quat_wxyz(rot)])
                quality = view_quality(view, ref, points)
                tcp = flange + kin.TCP_OFFSET * rot[:, 0]
                travel = float(np.linalg.norm(tcp - wrist.tcp_pos))
                if quality >= 10.:
                    spec = dict(xyz=tcp.tolist(), pitch=pitch, yaw=yaw, roll=0., path="line")
                    candidates.append((quality / (1 + 4 * travel), spec))
    for _, spec in sorted(candidates, key=lambda v: -v[0])[:6]:
        pair = {side: spec if side == arm else {"hold": True} for side in robot.ARMS}
        plan = robot.preview_both(**pair)
        if not plan.get("feasible"):
            continue
        # Empty-hand IK can choose a half-turn. Check the actual planned wrist.
        q = plan["final_joints"][arm]
        flange = kin.fk(arm, q)
        actual = sight.wrist_view([*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])])
        quality = view_quality(actual, ref, points)
        if quality >= 10.:
            return dict(feasible=True, camera=camera, step=state.step, move_both=pair,
                        ray_angle_deg=round(quality, 1), planned_steps=plan["paired_targets"])
    return dict(feasible=False, camera=camera, step=state.step,
                reason="No feasible view among the shortlisted wrist paths")


def alignment_action(measurement, predicted, entry, axis, tolerance, previous):
    """One feedback action per observed endpoint. Do not move sideways in contact."""
    tip = np.asarray(measurement["tip_xyz"])
    centre = np.asarray(measurement["surface_xyz"])
    error = measurement["position_error_m"]
    if error >= tolerance:
        return "stop", "Measurement uncertainty exceeds the insertion tolerance"
    if np.linalg.norm(tip - predicted) > tolerance + error:
        return "stop", "Tip moved relative to the gripper. Inspect the grasp"
    if np.linalg.norm(centre - entry) > tolerance + error:
        return "stop", "Entrance moved or the selected landmark changed"
    delta = centre - tip
    gap = float(delta @ axis)
    sideways = delta - gap * axis
    drift = float(np.linalg.norm(sideways))
    if previous:
        if previous["phase"] == "advance":
            return "stop", "Inspect the insertion result before a new attempt"
        if previous["phase"] == "retreat" and gap <= previous["gap"] + error:
            return "stop", "Withdrawal made no measurable progress"
        if previous["phase"] == "align" and drift >= previous["drift"] - error:
            return "stop", "Lateral correction made no measurable progress"
    if drift + error <= tolerance:
        return "advance", None
    if drift <= error or drift > 5 * tolerance:
        return "stop", "Lateral offset is unresolved or too large for a local correction"
    if previous and previous["count"] >= 2:
        return "stop", "Local correction budget spent"
    clearance = 3 * tolerance + error
    if gap < clearance:
        if clearance - gap > 5 * tolerance:
            return "stop", "Too far inside for a local withdrawal"
        return "retreat", -(clearance - gap + error) * axis
    return "align", sideways
