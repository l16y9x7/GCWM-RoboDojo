"""Bounded, read-only route comparisons. Trial geometry never enters the live registry."""

from copy import deepcopy

import numpy as np

from .height_evidence import compare_height_scene
from .preview_search import preview_passed


def _host(robot):
    from .hosts.robodojo_native import NativeToolkit

    host = getattr(robot._backend, "toolkit", None)
    return host if isinstance(host, NativeToolkit) else None


def _scene(host):
    scene = deepcopy(host._scene)
    host._supplement(scene, [], [])
    return scene


def _joints(host):
    from .hosts import robodojo_tools as tools

    state = host._primitives._last_obs["state"]
    return {arm: list(tools._joints(state, arm)) for arm in tools.ARMS}


def _trial(host, name, scene, request, **options):
    from .hosts import preview_ik
    from .hosts.robodojo_tools import batch_ik

    # Keep unreachable-angle diagnostics from speculative moves out of the
    # actor's own batch. Reuse only the pose solver's cache.
    with host._lock, batch_ik(), preview_ik.solving(host._primitives, name):
        return host._tools[name](scene=deepcopy(scene), **deepcopy(request), **options)


def transport_probe(robot):
    """Return a short-lived probe for normalized transport requests in the current cell."""
    host = _host(robot)
    if host is None:
        return None
    with host._lock:
        scene, joints = _scene(host), _joints(host)
    alternate, _ = compare_height_scene(robot._ledger.memory, scene)

    def probe(request):
        result = _trial(host, "preview_transport", scene, request)
        if alternate and preview_passed(result):
            second = _trial(host, "preview_transport", alternate, request)
            if not preview_passed(second):
                return second
        return result

    probe.joints = joints
    return probe


def advise_transport_height(robot, request, result):
    """Check the complete submitted delivery before pickup, once per unchanged cell."""
    memory, search = robot._ledger.memory, robot._ledger.preview_search
    if (
        not search
        or search.transport_height_checked
        or not preview_passed(result)
        or memory._transport_trial == "compare"
        or not request.get("retreat")
        or not memory.height_evidence.comparisons(memory)
    ):
        return result
    host = _host(robot)
    if host is None:
        return result
    alternate, notes = compare_height_scene(memory, _scene(host))
    if not alternate:
        return result
    search.transport_height_checked = True
    try:
        other = _trial(host, "preview_transport", alternate, request)
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return result
    hit = other.get("collision") or {}
    note = next((n for n in notes if n["obstacle"] == hit.get("obstacle")), None)
    if note and not preview_passed(other):
        info = dict(
            **note, risk=other["reason"], stage=other["failed_stage"], registry_unchanged=True
        )
        search.route_advice = {"height_check": info}
        return dict(result, height_check=info)
    return result


def _load(side, joints, payload):
    from .hosts import robodojo_kinematics as kin
    from .hosts.robodojo_scene import box_axes, solids

    pose = kin.fk(side, joints[side])
    tcp, rot = kin.tcp(pose), pose[:3, :3]
    box = dict(payload, center=tcp + rot @ payload["offset"], axes=rot @ box_axes(payload))
    return tcp, box, solids(box)


def _bottom(pieces):
    return min(float(t[2, 3] - np.abs(t[2, :3]) @ half[0]) for _, t, (_, half) in pieces)


def _carry(leg, payloads):
    if set(leg) != {"left", "right"}:
        return False
    for spec in leg.values():
        if (
            spec.get("gripper", 0)
            or "opening" in spec
            or "grasp" in spec
            or not (spec.get("hold") or "xyz" in spec)
        ):
            return False
    return any("xyz" in leg[side] for side in payloads)


def _detours(leg, joints, scene, hit):
    """Propose waypoints, never commands. Existing IK, timing and sweeps decide each trial."""
    from .hosts import robodojo_kinematics as kin
    from .hosts.robodojo_scene import world_size

    side = hit["arm"]
    obstacle = scene["obstacles"][hit["obstacle"]]
    payloads = scene["payloads"]
    moving = {a: _load(a, joints, p) for a, p in payloads.items() if "xyz" in leg[a]}
    tcp, box, pieces = moving[side]
    delta = np.subtract(leg[side]["xyz"], tcp)
    length = np.linalg.norm(delta[:2])
    if length < 0.01:
        return
    # Use the padded envelope for generating clearances. The actual sweep
    # tests every individual solid, including gaps between them.
    half = world_size(obstacle) / 2 + obstacle.get("margin", 0.0)
    center = np.asarray(obstacle["center"])
    top = center[2] + half[2]
    lift = max(0.01, top - _bottom(pieces) + 0.006)
    # Keep the original final pose and both hands' aperture commands intact.
    # The extra lift waypoint inherits the live orientation, even near a pole.
    for rise in dict.fromkeys((lift, max(lift + 0.018, delta[2]))):
        waypoint = {a: {"hold": True} for a in leg}
        for a, (at, _, _) in moving.items():
            waypoint[a] = dict(xyz=(at + [0.0, 0.0, rise]).tolist(), path="auto", gripper=0)
            if "speed" in leg[a]:
                waypoint[a]["speed"] = leg[a]["speed"]
        yield "lift_first", [waypoint, leg]
    # Route around either side of an intermediate obstruction. Shift the
    # payload, not the TCP, outside the obstacle's projected interval.
    tangent = delta[:2] / length
    normal = np.array([-tangent[1], tangent[0]])
    # The palm can be considerably wider than a held part. Include its offset
    # from the load centre when choosing both the bend and the lateral shift.
    pose = kin.fk(side, joints[side])
    centers, sizes = kin._hand_boxes((0.0, 1.0))
    grasp = centers @ pose[:2, :3].T + pose[:2, 3] - box["center"][:2]
    hull = np.max(np.abs(grasp) + sizes @ np.abs(pose[:2, :3].T), axis=0)
    extent = half[:2] + np.maximum(hull, world_size(box)[:2] / 2 + box.get("margin", 0.0))
    offset = center[:2] - box["center"][:2]
    along = offset @ tangent
    if 0 < along < length:
        reach = abs(tangent) @ extent + 0.006
        width = abs(normal) @ extent + 0.006
        for gap in sorted((offset @ normal + width, offset @ normal - width), key=abs):
            waypoints = []
            for travel in (max(0.0, along - reach), min(length, along + reach)):
                at = tcp + delta * (travel / length)
                at[:2] += gap * normal
                waypoint = {a: {"hold": True} for a in leg}
                waypoint[side] = dict(xyz=at.tolist(), gripper=0, path="auto")
                if "speed" in leg[side]:
                    waypoint[side]["speed"] = leg[side]["speed"]
                waypoints.append(waypoint)
            yield "around", [*waypoints, leg]


def _check(host, scene, path, loaded, trace=None):
    request = dict(candidates=[path], loaded_arms=loaded)
    result = _trial(host, "preview_routes", scene, request, _trace=trace)
    return result["routes"][0]


def _public(path):
    # Omit only parser defaults. No opening, contact, release or grip changes
    # are eligible, so these commands can be passed back to preview_routes.
    return [
        {
            a: {
                k: v
                for k, v in spec.items()
                if k != "gripper" and not (k == "path" and v == "auto")
            }
            for a, spec in pair.items()
        }
        for pair in deepcopy(path)
    ]


def _compare(host, memory, leg, row, loaded, *, try_detour=True):
    scene = _scene(host)
    alternate, notes = compare_height_scene(memory, scene)
    tested = alternate or scene
    conflict, diagnostic = False, {}
    hit = row.get("collision") or {}
    if preview_passed(row):
        if not alternate:
            return {}, None
        other = _check(host, alternate, [leg], loaded)
        hit = other.get("collision") or {}
        note = next((item for item in notes if item["obstacle"] == hit.get("obstacle")), None)
        if not note or preview_passed(other):
            return {}, None
        conflict = True
        diagnostic["height_check"] = dict(**note, risk=other["reason"], registry_unchanged=True)
    elif not hit:
        return {}, None

    side = hit.get("arm")
    if (
        not try_detour
        or side not in scene["payloads"]
        or "xyz" not in leg[side]
        or hit.get("obstacle") not in scene["obstacles"]
        or hit.get("body") not in ("payload", "gripper")
    ):
        return diagnostic, None
    joints = _joints(host)
    for kind, path in _detours(leg, joints, tested, hit):
        trace = [] if conflict and kind == "lift_first" and hit["body"] == "payload" else None
        try:
            trial = _check(host, tested, path, loaded, trace)
            if not preview_passed(trial):
                continue
            if alternate and not preview_passed(_check(host, scene, path, loaded)):
                continue
        except (TypeError, ValueError, ArithmeticError):
            continue
        diagnostic["route_option"] = dict(
            kind=kind,
            segments=_public(path),
            paired_targets=trial["paired_targets"],
            geometry_only=True,
        )
        if trace:
            direct = []
            if preview_passed(_check(host, scene, [leg], loaded, direct)) and direct:
                return diagnostic, (side, joints, scene, direct[0], trace[0])
        break
    return diagnostic, None


def advise_route(robot, tool, kwargs, result):
    """Explain the preferred route, or a blocked one if none passed. No auto-dispatch."""
    host = _host(robot)
    if host is None or not host._scene.get("payloads"):
        return
    rows = result["routes"] if tool == "preview_routes" else [result]
    routes = kwargs["candidates"] if tool == "preview_routes" else [[kwargs]]
    chosen = next((i for i, r in enumerate(rows) if preview_passed(r)), None)
    search = robot._ledger.preview_search
    if chosen is not None:
        if search:
            search.route_advice = None
        if not robot._ledger.memory.height_evidence.comparisons(robot._ledger.memory):
            return
    for i, (path, row) in enumerate(zip(routes, rows, strict=True)):
        if (
            chosen is not None
            and i != chosen
            or len(path) != 1
            or not _carry(path[0], host._scene["payloads"])
        ):
            continue
        hit = row.get("collision") or {}
        if chosen is None and (
            hit.get("body") not in ("payload", "gripper")
            or hit.get("obstacle") not in host._scene["obstacles"]
            or search
            and search.detour_checked
        ):
            continue
        try:
            data, samples = _compare(
                host,
                robot._ledger.memory,
                path[0],
                row,
                sorted(robot._loaded_arms()),
                try_detour=not search or not search.detour_checked,
            )
        except (ArithmeticError, KeyError, TypeError, ValueError):
            # A diagnostic must never replace the authoritative host result.
            return
        if search and (data or chosen is None):
            search.detour_checked = True
        if data:
            row.update(deepcopy(data))
            if search:
                search.route_advice = data
            if samples:
                _show_profile(robot, data, *samples)
        break


def _show_profile(robot, data, side, start, scene, direct, raised):
    note = data["height_check"]
    key = (
        side,
        note["obstacle"],
        note["registered_top_m"],
        note["observed_top_m"],
        tuple(round(v, 3) for v in data["route_option"]["segments"][-1][side]["xyz"]),
    )
    if key in getattr(robot, "_drawn_profiles", ()) or any(
        label.startswith("clearance_") for label, _, _ in robot._show_requests
    ):
        return
    try:
        from .goal_overlay import clearance_profile
        from .hosts.robodojo_scene import world_size
        from .views import _jpeg

        obstacle = scene["obstacles"][note["obstacle"]]
        payload = scene["payloads"][side]
        origin = _load(side, start, payload)[1]["center"][:2]
        delta = _load(side, direct[-1], payload)[1]["center"][:2] - origin
        if np.linalg.norm(delta) < 0.01:
            return
        axis = delta / np.linalg.norm(delta)
        edge = (np.asarray(obstacle["center"][:2]) - origin) @ axis - np.abs(axis) @ (
            world_size(obstacle)[:2] / 2 + obstacle.get("margin", 0.0)
        )

        def profile(targets):
            line = []
            for q in [start, *targets]:
                pieces = _load(side, q, payload)[2]
                front = max(
                    (t[:2, 3] - origin) @ axis + np.abs(axis @ t[:2, :3]) @ half[0]
                    for _, t, (_, half) in pieces
                )
                line.append((front * 1000, _bottom(pieces) * 1000))
            return line

        diagram = clearance_profile(
            side,
            note,
            edge * 1000,
            profile(direct),
            profile(raised),
            obstacle.get("margin", 0.0) * 1000,
        )
        jpeg = _jpeg(diagram)
    except (
        ArithmeticError,
        AttributeError,
        IndexError,
        KeyError,
        RuntimeError,
        TypeError,
        OSError,
        ValueError,
    ):
        return
    if not hasattr(robot, "_drawn_profiles"):
        robot._drawn_profiles = set()
    robot._drawn_profiles.add(key)
    label = f"clearance_{side}_step_{robot._ledger.memory.step}_{len(robot._show_requests) + 1}.jpg"
    robot._show_requests.append((label, None, jpeg))
    if search := robot._ledger.preview_search:
        search.bind_forecast(
            label, robot._ledger.memory,
            f"Forecast only · step {robot._ledger.memory.step} · {side} to {key[-1]} m. "
            f"{note['obstacle']} top {note['registered_top_m']} m registered, "
            f"{note['observed_top_m']} m observed.", route=data,
        )
