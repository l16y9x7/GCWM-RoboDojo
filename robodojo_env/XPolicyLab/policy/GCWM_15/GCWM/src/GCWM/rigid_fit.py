"""Map corresponding object points to X5 wrist goals. Predictions never certify contact."""
import math
from copy import deepcopy
from functools import partial
from itertools import chain

import numpy as np

from .hosts import robodojo_kinematics as kin
from .hosts.robodojo_tools import batch_ik
from .robodojo import _arm, _floats


HINT = ("Rigid alignment before contact: robo.solve_moves([dict(arm=arm, step=measurement_step, "
        "fit=[(held_xyz, goal_xyz), ...])]). World m, 1 point keeps wrist, 2 align a line, "
        "3 noncollinear fix pose. Optional edge_lift=outward_xyz on 2 points allows one end higher "
        "for approach only. Inspect next_move and remeasure before insert.")


class _Unresolved(ValueError):
    """A valid pair list with insufficient independent information."""


def _rotation(source, target, noise):
    """Least-squares proper rotation, with minimum twist for a single observable axis."""
    if len(source) == 1:
        return np.eye(3)
    x = source - source.mean(0)
    y = target - target.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    floor = max(1.e-14, len(x) * noise**2)
    if s[0] <= floor:
        raise _Unresolved("Unresolved fit axis. Measure separated corresponding points.")
    if s[1] <= max(floor, s[0] * 1.e-10):
        a, b = u[:, 0], vt[0]
        dot = float(a @ b)
        if dot < -1 + 1.e-8:
            raise _Unresolved("Reversed axis. Check point order or add a noncollinear pair.")
        cross = np.cross(a, b)
        skew = np.cross(np.eye(3), cross)
        return np.eye(3) + skew + skew @ skew / (1 + dot)
    v = vt.T
    return v @ np.diag([1., 1., np.linalg.det(v @ u.T)]) @ u.T


def _angles(rotation):
    # The normal display rounds the last degree near vertical. Preserve it here:
    # even a sub-degree error at the wrist can miss a distant object endpoint.
    axis = rotation[:, 0]
    h = math.hypot(axis[0], axis[1])
    if h < 1.e-10:
        return kin.angles(rotation)
    pitch = math.degrees(math.atan2(-axis[2], h))
    yaw = (math.degrees(math.atan2(axis[1], axis[0])) + 90.) % 360. - 180.
    roll = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    return pitch, yaw, roll


def _goals(source, target, noise, tolerance):
    """Keep an already valid wrist when possible, then try rigid and relaxed fits."""
    rotation = _rotation(source, target, noise)
    centred = source - source.mean(0)
    dest = target.mean(0)

    def residual(r):
        return float(np.linalg.norm(centred @ r.T + dest - target, axis=1).max())

    identity = np.eye(3)
    turn = kin.rotation_error(identity, rotation)
    if turn < 1.e-6:
        yield identity, residual(identity)
        return
    if residual(identity) + noise <= tolerance:
        yield identity, residual(identity)
    yield rotation, residual(rotation)
    # If IK hits a limit, use only the available feature tolerance to reduce turn.
    reach = np.linalg.norm(centred, axis=1).max()
    slack = tolerance - noise - residual(rotation)
    if slack > 0 and reach > 0 and residual(identity) > tolerance:
        fraction = 1 - min(.5, .8 * slack / (reach * math.radians(turn)))
        if fraction < .99:
            closer = kin.slerp(identity, rotation, fraction)
            yield closer, residual(closer)


def _edge_pose(wrist, arm, local, target):
    """Fit two endpoints in joint space, leaving roll about their line free."""
    q = np.asarray(wrist.joints)
    lo, hi = np.asarray(kin.JOINT_LIMITS).T
    best = math.inf, None, None
    for _ in range(40):
        jac, pose = kin.jacobian(arm, q, kin.TCP_OFFSET)
        rot, tcp = pose[:3, :3], kin.tcp(pose)
        radii = local @ rot.T
        residual = target - (tcp + radii)
        error = float(np.linalg.norm(residual, axis=1).max())
        if error < best[0]:
            best = error, tcp, rot
        if error < .00005:
            break
        # For each point the angular contribution is omega cross (point - tcp).
        moment = np.cross(jac[3:].T[None, :, :], radii[:, None, :])
        j = (jac[:3] + moment.transpose(0, 2, 1)).reshape(-1, len(q))
        for _ in range(len(q) + 1):
            step = np.linalg.solve(j.T @ j + .008**2 * np.eye(len(q)), j.T @ residual.ravel())
            blocked = ((q <= lo + 1.e-8) & (step < 0)) | ((q >= hi - 1.e-8) & (step > 0))
            if not blocked.any():
                break
            j[:, blocked] = 0.
        norm = np.linalg.norm(step)
        if norm < 1.e-6:
            break
        q = np.clip(q + step * min(1., .25 / norm), lo, hi)
    return best


def _edge_targets(target, lift):
    """Keep the length and horizontal midpoint. One end stays at nominal depth."""
    axis = target[1] - target[0]
    length = float(np.linalg.norm(axis))
    height = float(np.linalg.norm(lift))
    if (not 0 < height < length or abs(lift @ axis) > 1.e-6 * length * height):
        raise ValueError("edge_lift must be perpendicular to the target edge and shorter than it.")
    yield target, None, 0.
    for scale in (.25, .5, .75, 1.):
        half = axis * (.5 * math.sqrt(1 - (height * scale / length)**2))
        flat = target.mean(0) + np.array([-half, half])
        for i in range(2):
            raised = flat.copy()
            raised[i] += lift * scale
            yield raised, i, height * scale


def _options(state, *, arm, fit, step, tolerance=.003, error_m=0., contact=None,
             path="line", speed=.25, edge_lift=None):
    arm = _arm(arm)
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step != state.step:
        raise ValueError("Use held points measured at the current step.")
    tolerance, noise = _floats((tolerance, error_m), 2, "tolerance, error_m")
    if tolerance <= 0 or noise < 0:
        raise ValueError("Use a positive tolerance and nonnegative error_m in metres.")
    points = np.asarray(fit, dtype=float)
    if (points.ndim != 3 or points.shape[1:] != (2, 3) or not len(points)
            or not np.isfinite(points).all()):
        raise ValueError("fit needs finite world xyz pairs [(held_xyz, goal_xyz), ...].")
    source, target = points[:, 0], points[:, 1]
    wrist = state.arm(arm)
    current = kin.rot_from_quat(wrist.eef_quat)
    offsets = source - np.asarray(wrist.tcp_pos)
    local = offsets @ current

    def request(xyz, rotation=None):
        move = dict(xyz=xyz.tolist(), path=path, speed=speed, gripper=0)
        if rotation is not None:
            pitch, yaw, roll = _angles(rotation)
            move.update(pitch=pitch, yaw=yaw, roll=roll)
        command = {a: move if a == arm else dict(hold=True) for a in ("left", "right")}
        if contact is not None:
            command["contact"] = deepcopy(contact)
        return command

    edge = []
    if edge_lift is not None:
        if len(source) != 2:
            raise ValueError("edge_lift needs two points with free twist for approach only.")
        edge = list(_edge_targets(target, np.asarray(_floats(edge_lift, 3, "edge_lift"))))
    # Check the exact, minimum-turn alignment before trying any optional setup.
    goals = list(_goals(source, target, noise, tolerance))
    for delta, residual in goals:
        xyz = target.mean(0) - delta @ offsets.mean(0)
        command = request(xyz, None if np.array_equal(delta, np.eye(3)) else delta @ current)
        yield command, local, target, residual, tolerance, noise, None
    for adjusted, index, height in edge:
        residual, xyz, rot = _edge_pose(wrist, arm, local, adjusted)
        if residual > tolerance:
            continue
        setup = dict(raised_point=index, lift_mm=round(height * 1000, 3), goals=adjusted.tolist(),
                     turn_deg=round(kin.rotation_error(current, rot), 2))
        yield request(xyz, rot), local, adjusted, residual, tolerance, noise, setup


def _endpoint(arm, local, target, tol, metrics, report):
    joints = (report.get("final_joints") or {}).get(arm)
    if joints is None:
        return dict(report, predicted_reached=False, reason="No reliable wrist endpoint for this pose.")
    pose = kin.fk(arm, joints)
    delta = target - (kin.tcp(pose) + local @ pose[:3, :3].T)
    errors = np.linalg.norm(delta, axis=1)
    worst = int(np.argmax(errors))
    drift = float(errors[worst])
    if not math.isfinite(drift):
        return dict(report, predicted_reached=False, reason="No finite wrist endpoint for this pose.")
    if drift > tol + 1.e-10:
        return dict(report, predicted_reached=False, point=worst, max_error_mm=round(1000 * drift, 3),
                    reason="Wrist reachable but held feature misses goal.")
    metrics.update(drift=drift, worst=worst, correction=delta)
    return report


def solve_fit(robot, candidates, *, execute, milestones):
    """Use the public preview and move paths. Evaluate every point at the actual IK endpoint."""
    if type(execute) is not bool:
        raise ValueError("execute must be True or False")
    state = robot.state()
    search = robot._ledger.preview_search
    result = dict(selected_index=None, motion=None, next_move=None, checked=0, skipped={}, failure=None)
    with batch_ik():
        for index, spec in enumerate(candidates):
            if not isinstance(spec, dict) or "fit" not in spec:
                raise ValueError("Use a separate solve_moves call for ordinary moves.")
            arm = spec.get("arm")
            try:
                options = _options(state, **spec)
                first = next(options)
            except _Unresolved as exc:
                result["failure"] = dict(index=index, reason=str(exc))
                continue
            for command, local, target, residual, tol, noise, setup in chain((first,), options):
                if residual > tol + 1.e-10:
                    result["failure"] = dict(index=index, reason="Rigid point mismatch. Check corresponding marks.",
                                             max_error_mm=round(1000 * residual, 3))
                    continue
                if search and not search.remaining():
                    result.update(stop="preview_budget", untested_from=index)
                    return result
                metrics = {}
                check = partial(_endpoint, arm, local, target, tol, metrics)
                report = robot._preview_pair(**command, check_endpoint=check)
                result["checked"] += 1
                if not metrics:
                    result["failure"] = dict(index=index, reason=report.get("reason") or
                                             "No reliable wrist endpoint for this pose.")
                    for key in ("point", "max_error_mm", "collision"):
                        if key in report:
                            result["failure"][key] = report[key]
                    continue
                drift, worst, correction = metrics["drift"], metrics["worst"], metrics["correction"]
                fit = dict(geometry_only=True, step=state.step, max_error_mm=round(1000 * drift, 3),
                           worst_point=worst, residual_xyz_m=correction[worst].tolist())
                source, nominal = np.asarray(spec["fit"], dtype=float).transpose(1, 0, 2)
                initial = float(np.linalg.norm(nominal - source, axis=1).max())
                if not execute and initial + noise <= tol:
                    fit["already_within_tolerance_mm"] = round(initial * 1000, 3)
                if setup is not None:
                    remaining = np.linalg.norm(nominal - target + correction, axis=1)
                    setup["nominal_miss_mm"] = (remaining * 1000).round(3).tolist()
                    fit["edge_setup"] = setup
                    fit["note"] = (f"Approach only, free twist, {setup['lift_mm']} mm lift. Error refers "
                                   "to the proposed edge goals. Recheck both ends before insertion.")
                if drift + noise > tol:
                    fit["warning"] = "Measurement uncertainty crosses tolerance. Recheck actual features."
                result.update(failure=None, selected_index=index, preview=report, fit=fit)
                if execute:
                    result["motion"] = robot.move_both(**command, milestones=milestones)
                else:
                    result["next_move"] = command
                return result
    return result
