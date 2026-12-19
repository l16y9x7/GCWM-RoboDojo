"""Optional preflight for a second view of horizontal boundaries at the current endpoint."""

import numpy as np

from .contact import view_quality
from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight
from .observer import shortlist
from .robodojo import _side_args


def _mask(view, state, arm, joints, *, both=True):
    data = {}
    for side in kin.ARMS if both else (arm,):
        wrist = state.arm(side)
        data[side + "_ee_joint_state"] = [wrist.gripper]
        data[side + "_arm_joint_state"] = joints if side == arm else wrist.joints
    # The wrist's own finger mask is invariant under arm motion.
    flange = view.pose @ np.linalg.inv(sight.WRIST_MOUNT)
    data[arm + "_ee_pose"] = [*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])]
    return sight.robot_pixels(view, data, own=arm)


def _coverage(view, rings, mask):
    r, c, d = view.project(rings)
    visible = ((d > 0) & (r >= 5) & (c >= 5)
               & (r < view.shape[0] - 5) & (c < view.shape[1] - 5))
    visible[visible] &= ~mask[np.rint(r[visible]).astype(int), np.rint(c[visible]).astype(int)]
    return visible.mean(axis=1)


def _poses(arm, state, head, points, rings, own):
    wrist = state.arm(arm)
    center = (rings.max(axis=(0, 1)) + rings.min(axis=(0, 1))) / 2
    choices = []
    for pitch in (15., 30., 45., 60., 75.):
        for yaw in dict.fromkeys((wrist.yaw, -85., -55., -25., 0., 25., 55., 85.)):
            rot = kin.orientation(pitch, yaw, 0.)
            mount = rot @ sight.WRIST_MOUNT[:3]
            # Also aim above image centre to keep fingertips off the perimeter.
            for lift in (0., .22):
                ray = lift * mount[:, 1] - mount[:, 2]
                for distance in (.22, .29, .36):
                    flange = center - distance * ray - mount[:, 3]
                    view = sight.wrist_view([*flange, *kin.quat_wxyz(rot)])
                    if view.pos[2] < points[:, 2].max() + .08:
                        continue
                    angle = view_quality(view, head, points)
                    if angle < 10:
                        continue
                    coverage = _coverage(view, rings, own)
                    if coverage.min() < .75:
                        continue
                    xyz = flange + kin.TCP_OFFSET * rot[:, 0]
                    travel = np.linalg.norm(xyz - wrist.tcp_pos)
                    score = (1 - coverage.min()) + travel - min(angle, 50) / 250
                    spec = dict(xyz=xyz.round(6).tolist(), pitch=pitch, yaw=yaw,
                                roll=0., path="line")
                    choices.append((score, arm, spec))
    return sorted(choices, key=lambda row: row[0])


def _suggest(robot, targets):
    state = robot._latest_state()
    if state.truncated or robot._handoff_active(state.step):
        return None
    blocked = robot._loaded_arms().union(
        robot._ledger.memory._holds, robot._pending_open, robot._withdrawals,
        robot._disputed_holds, robot._insert_corridors, robot._release_supports,
    )
    for arm, check in robot._grasp_checks.items():
        if check.grasp or check.releasing:
            blocked.add(arm)
    if blocked.issuperset(robot.ARMS):
        return None
    blocked.update(robot.scene()["payloads"])
    if blocked.issuperset(robot.ARMS):
        return None
    names, xyz, radii = zip(*targets, strict=True)
    points = np.array(xyz, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if (points.shape != (len(names), 3) or radii.shape != (len(names),)
            or not np.isfinite(points).all() or not np.isfinite(radii).all() or (radii <= 0).any()):
        return None
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    circle = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    rings = points[:, None] + radii[:, None, None] * circle
    head = robot._view("cam_head", state.step)
    current = []
    wrists = {}
    for arm in robot.ARMS:
        wrist = state.arm(arm)
        view = sight.wrist_view([*wrist.eef_pos, *wrist.eef_quat])
        mask = _mask(view, state, arm, wrist.joints)
        angle = view_quality(view, head, points)
        current.append((_coverage(view, rings, mask), angle))
        if arm not in blocked:
            wrists[arm] = view
    prior = max(cov.min() for cov, _ in current)
    parallax = max((a for cov, a in current if cov.min() >= .75), default=0.)
    if prior > .90 and parallax >= 20:
        return None
    choices = []
    for arm, view in wrists.items():
        # Approximate the stationary finger mask for ranking only. Recompute
        # both arms at the planned endpoint before offering a move.
        own = _mask(view, state, arm, state.arm(arm).joints, both=False)
        ranked = _poses(arm, state, head, points, rings, own)
        choices.extend(shortlist(ranked, arm, state,
                                 joint_feedback=getattr(robot, "_joint_feedback", False)))
    # Try both hands before a second pose on the same side. Bound the number
    # of full collision checks even when all alternatives start in contact.
    choices.sort(key=lambda row: row[0])
    first = [next(row for row in choices if row[1] == arm)
             for arm in dict.fromkeys(row[1] for row in choices)]
    ranked = first + [row for row in choices if row not in first]
    for _, arm, spec in ranked[:3]:
        pair = {side: spec if side == arm else {"hold": True} for side in robot.ARMS}
        # Apply ordinary RGB and host guards. Do not enter the actor's preview
        # history, advance its search or register an attempted observation.
        result = robot._readonly("preview_both", {s: _side_args(s, v) for s, v in pair.items()})
        if not (result.get("feasible") and result.get("predicted_reached")
                and result.get("paired_targets")):
            continue
        joints = result["final_joints"][arm]
        fk = kin.fk(arm, joints)
        view = sight.wrist_view([*fk[:3, 3], *kin.quat_wxyz(fk[:3, :3])])
        angle = view_quality(view, head, points)
        coverage = _coverage(view, rings, _mask(view, state, arm, joints))
        if angle < 10 or coverage.min() < .75:
            continue
        if coverage.min() < prior + .10 and (parallax >= 20 or angle < parallax + 10):
            continue
        # The fixed camera remains the primary measurement. Do not move
        # fingers or links over its required arc just to frame a second view.
        mask = sight.robot_pixels(head, {
            arm + "_arm_joint_state": joints, arm + "_ee_joint_state": [state.arm(arm).gripper],
        })
        if _coverage(head, rings, mask).min() < .8:
            continue
        return dict(
            camera=f"cam_{arm}_wrist", step=state.step, move_both=pair,
            planned_steps=result["paired_targets"],
            projected_rim_fraction={key: round(float(n), 2)
                                    for key, n in zip(names, coverage, strict=True)},
            best_current_min_fraction=round(float(prior), 2), ray_angle_deg=round(angle, 1),
            prior_ray_angle_deg=round(parallax, 1),
            note=("Optional if free. Projection only. Check visibility and remeasure "
                  "at the new step."),
        )
    return None


def suggest_observer(robot, targets):
    """Preflight an optional empty-wrist move. Targets are (label, xyz_m, radius_m)."""
    if not targets:
        return None
    try:
        return _suggest(robot, targets)
    except (AttributeError, LookupError, TypeError, ValueError, RuntimeError,
            OSError, ArithmeticError):
        # Static RGB archives and offline tools can lack scene or IK feedback.
        return None
