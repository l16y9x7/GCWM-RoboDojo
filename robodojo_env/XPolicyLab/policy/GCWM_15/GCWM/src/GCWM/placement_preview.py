"""Read-only end-pose advice for Lite. No path result, contact or observation is inferred."""
from copy import deepcopy
from functools import lru_cache

import numpy as np

from .hosts import robodojo_kinematics as kin
from .hosts.robodojo_scene import box_axes
from .preview_search import preview_passed
from .relative_goal import reference_box
from .robodojo import MOVE_TOL_DEG, MOVE_TOL_MM


def _box(proxy):
    # Memory keeps world extents and, for oriented proxies, the original local sizes.
    shape = proxy.get("shape", proxy)
    return dict(center=proxy["center"], size=shape["size"], axes=box_axes(shape).tolist())


def _turn(rotation, command):
    angles = (command.get(k) for k in ("pitch", "yaw", "roll"))
    return kin.requested_orientation(rotation, *angles)[0]


def _solve(arm, joints, position, axes):
    """Cache only deterministic IK. Never reuse a collision, load or route verdict."""
    target = np.eye(4)
    target[:3, 3] = position
    target[:3, :3] = np.reshape(axes, (3, 3))
    quick = kin.solve(arm, target, joints, iterations=32)
    if quick.ok and not quick.collides:
        return quick
    return kin.best_solution(arm, target, joints, extra_seeds=[(0.,) * 6], iterations=64)


def _endpoint(robot, request, source, probe):
    arm = request["arm"]
    wrist = robot._latest_state().arm(arm)
    rot = kin.rot_from_quat(wrist.eef_quat)
    for pair in request["approach"]:
        rot = _turn(rot, pair[arm])
    grip = request["approach"][-1][arm]
    offset = rot.T @ np.subtract(source["center"], grip["xyz"])
    local_axes = rot.T @ box_axes(source)

    def box_at(xyz, axes):
        return dict(center=(np.asarray(xyz) + axes @ offset).tolist(),
                    axes=(axes @ local_axes).tolist(), size=source["size"])

    poses = {}
    carry = request["carry"]
    for i, pair in enumerate(carry):
        cmd = pair[arm]
        rot = _turn(rot, cmd)
        if "xyz" in cmd and i == len(carry) - 2 and i > 0:
            poses["via"] = (cmd, rot)
    end = carry[-1][arm]
    goal = box_at(end["xyz"], rot)
    if not probe:
        return goal, None, {}
    poses["place"] = (end, rot)
    exit_cmd = request["retreat"][0][arm]
    if "xyz" in exit_cmd:
        poses["exit"] = (exit_cmd, _turn(rot, exit_cmd))

    if not hasattr(robot, "_endpoint_ik"):
        robot._endpoint_ik = lru_cache(maxsize=96)(_solve)
    errors = {}
    for label, (cmd, axes) in poses.items():
        ik = robot._endpoint_ik(arm, tuple(wrist.joints), tuple(cmd["xyz"]), tuple(axes.flat))
        mm = ik.pos_err_m * 1000.
        if (ik.collides or mm > cmd.get("position_tol_mm", MOVE_TOL_MM)
                or ik.rot_err_deg > cmd.get("angle_tol_deg", MOVE_TOL_DEG)):
            errors[label] = ("table clearance" if ik.collides
                             else f"{mm:.2f} mm / {ik.rot_err_deg:.2f} deg")
        if label == "place":
            fk = kin.fk(arm, ik.q)
            estimate = box_at(kin.tcp(fk), fk[:3, :3])
    return goal, estimate, errors


def _draw(robot, arm, goal, estimate, reference, within, automatic):
    from .goal_overlay import draw_goal_overlay
    from .views import _jpeg, _rgb

    key = (arm, tuple(np.round(goal["center"], 4)), tuple(np.round(np.ravel(goal["axes"]), 3)),
           tuple(goal["size"]))
    if automatic and (key in getattr(robot, "_drawn_goals", ()) or
                      any(label.startswith("goal_") for label, _, _ in robot._show_requests)):
        return False
    camera = "cam_head"
    try:
        rgb = draw_goal_overlay(robot.image(camera), robot._view(camera, -1), goal=goal,
                                estimate=estimate, reference=reference, within=within)
        if rgb is None:
            return False
        data = _jpeg(_rgb(rgb))
    except (AttributeError, KeyError, RuntimeError, ValueError, TypeError, OSError):
        # A pending or missing image must not hide the numeric diagnosis.
        return False
    if not hasattr(robot, "_drawn_goals"):
        robot._drawn_goals = set()
    robot._drawn_goals.add(key)
    label = f"goal_{arm}_step_{robot._ledger.memory.step}_{len(robot._show_requests) + 1}.jpg"
    robot._show_requests.append((label, None, data))
    return label


def goal_caption(note, step):
    """Keep the forecast interpretable if only the image survives history compression."""
    errors = ", ".join(f"{k} {v}" for k, v in note.get("point_ik_miss", {}).items())
    key = f" · preview {note['preview']}" if "preview" in note else ""
    return (f"Forecast only · step {step}{key} · {note['arm']} {note['object']}. "
            "Cyan = planned, dashed orange = point IK."
            + (f" Miss: {errors}." if errors else f" Planned center {note['planned_center_m']} m."))


def annotate_transport(robot, request, result, relative_to=None, overlay=None):
    """Augment a direct delivery only. A handoff point or a partial lift is not a goal."""
    name, arm = request["object_name"], request["arm"]
    memory, search = robot._ledger.memory, robot._ledger.preview_search
    explicit = relative_to is not None or overlay is True
    if (not request["retreat"] or isinstance(request.get("next_approach"), dict)
            or "xyz" not in request["approach"][-1][arm] or "xyz" not in request["carry"][-1][arm]):
        return result
    early = result.get("failed_stage") in ("approach", "close", "carry")
    if search:
        search.at_endpoint(memory)
        if preview_passed(result):
            search.resolve_placement(name, arm)
    if search and (not early or explicit):
        search.goal_previews.pop((name, arm), None)
    # One automatic probe per arm per cell. Do not multiply IK by a candidate sweep.
    auto = early and search and arm not in search.goal_probes
    if not explicit and not auto:
        return result
    if name not in memory.boxes:
        return result
    try:
        probe = bool(auto or overlay is True)
        if probe and search:
            search.goal_probes.add(arm)
        source = reference_box(memory, name) or _box(memory.boxes[name])
        goal, estimate, misses = _endpoint(robot, request, source, probe)
        note = dict(object=name, arm=arm, planned_center_m=np.round(goal["center"], 5).tolist())
        reference = None
        if relative_to is not None:
            if isinstance(relative_to, str) and relative_to not in memory.boxes:
                matches = memory._fit_boxes(relative_to)
                if len(matches) == 1:
                    relative_to = matches[0]
            reference = reference_box(memory, relative_to)
            if reference is None or memory.owners.get(name) == memory.owners.get(relative_to):
                note["relative_to"] = "unbound; use a separate protected destination"
                reference = None
            else:
                note["relative_to"] = relative_to
                if not (memory.selected_transport(result)
                        and memory.remember_placement(name, relative_to, goal["center"], goal["axes"])):
                    note["intent_saved"] = False
        if misses:
            if search:
                note["preview"] = search.checked
            note["point_ik_miss"] = misses
            note["next"] = ("Recheck grip or wrist pose and destination reach before pickup."
                            if "place" in misses else "Revise waypoint and recheck path.")
        if overlay is True or (overlay is None and "place" in misses):
            drawn = _draw(robot, arm, goal, estimate, reference,
                          "place" not in misses, overlay is None)
            if drawn:
                note["overlay"] = "planned vs IK only"
                if search:
                    note.update(step=memory.step, preview=search.checked)
                    search.bind_forecast(drawn, memory, goal_caption(note, memory.step),
                                         automatic=overlay is None, note=note)
            elif overlay is True:
                note["overlay"] = "unavailable"
        if search and misses:
            search.goal_previews[(name, arm)] = deepcopy(note)
        if explicit or misses:
            return dict(result, goal_preview=note)
    except (ArithmeticError, AttributeError, LookupError, RuntimeError, TypeError, ValueError):
        # No dependable geometry. Keep the actual route verdict.
        if explicit:
            return dict(result, goal_preview={"status": "unavailable"})
    return result
