"""Compare a registered movable support at several hypothetical table positions."""

import math
from copy import deepcopy
from numbers import Real


def layout_shifts(center, shifts_xy):
    """Always include the original pose. Optional defaults assume +y points away."""
    if shifts_xy is None:
        # Compare a shorter reach and shared access without assuming a specific task.
        dx = -float(center[0])
        shifts_xy = [(0., -.10)]
        if abs(dx) >= .025:
            shifts_xy += [(dx, 0.), (dx, -.10)]
        else:
            shifts_xy += [(0., -.05), (0., -.15)]
    if not isinstance(shifts_xy, (list, tuple)) or len(shifts_xy) > 3:
        raise ValueError("Pass up to 3 shifts in a list or tuple. Use [] for the current position only.")
    offsets = [[0., 0.]]
    for xy in shifts_xy:
        try:
            pair = tuple(xy)
        except TypeError as exc:
            raise ValueError("Each shift is (dx, dy) in metres") from exc
        if (isinstance(xy, (dict, set, frozenset)) or len(pair) != 2 or
                any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in pair)):
            raise ValueError("Each shift is two finite numbers (dx, dy) in metres")
        delta = list(map(float, pair))
        if delta in offsets:
            raise ValueError("Use distinct nonzero shifts. The current position is included automatically.")
        offsets.append(delta)
    return offsets


def layout_routes(route, offsets, last_n, arm):
    """Translate world targets only. Preserve earlier segments and independent arm motion."""
    if type(last_n) is not int or not 1 <= last_n <= len(route):
        raise ValueError("last_n must count 1 or more final segments of this route")
    if arm not in (None, "left", "right", "both"):
        raise ValueError("arm must be left, right or both")
    moving = {a for step in route[-last_n:] for a in ("left", "right") if "xyz" in step[a]}
    if not moving or (arm is not None and arm != "both" and arm not in moving):
        raise ValueError("Include a moving xyz target for the support in the last_n segments")
    if arm is None and len(moving) > 1:
        raise ValueError("Set arm to left, right or both to select which targets follow the support")
    selected = moving if arm in (None, "both") else {arm}

    def translate(point, delta):
        x, y, z = point
        dx, dy = delta
        return [x + dx, y + dy, z]

    candidates = []
    for delta in offsets:
        candidate = deepcopy(route)
        for step in candidate[-last_n:]:
            for a in selected:
                pose = step[a]
                if "xyz" not in pose:
                    continue
                pose["xyz"] = translate(pose["xyz"], delta)
                if "grasp" in pose:
                    grasp = pose["grasp"]
                    grasp["contacts"] = [translate(p, delta) for p in grasp["contacts"]]
        candidates.append(candidate)
    return candidates


def layout_pickup(pickup, support, scene, steps, last_n, arm):
    """Normalize an optional transport hypothesis without changing live load state."""
    from .gripper import held_width_mm, opening_for_gap
    from .robodojo import _floats

    if not isinstance(pickup, dict) or set(pickup) - {"held_span_mm", "gap_mm"} != {"name", "xyz"}:
        raise ValueError("Use pickup=dict(name=part, xyz=grasp_tcp, held_span_mm=held_width)")
    width = held_width_mm(held_span_mm=pickup.get("held_span_mm"), gap_mm=pickup.get("gap_mm"))
    name = pickup["name"]
    if not isinstance(name, str) or name in ([support] if isinstance(support, str) else support) or name not in scene["obstacles"]:
        raise ValueError("Protect the pickup object separately from the support first")
    if len(steps) <= last_n:
        raise ValueError("Put a fixed pickup exit before the last_n destination segments")
    first = steps[0]
    moving = [a for a in ("left", "right") if "xyz" in first[a]]
    if len(moving) != 1 or arm not in (None, moving[0]):
        raise ValueError("Use one carrying arm at the pickup exit and the destination")
    side = moving[0]
    if not any("xyz" in step[side] for step in steps[-last_n:]):
        raise ValueError("The pickup arm must carry the part to the shifted destination")
    other = "left" if side == "right" else "right"
    pose = first[side]
    if (not first[other].get("hold") or "contact" in first or "grasp" in pose
            or "pitch" not in pose or "yaw" not in pose):
        raise ValueError("Use a free pickup exit with pitch and yaw, other arm held, no grasp or contact")
    if side in scene["payloads"]:
        raise ValueError("The pickup arm already has a payload")
    for step in steps:
        if step[side].get("gripper") or "grasp" in step[side]:
            raise ValueError("Compare transport only. Omit gripper and grasp commands on the pickup arm")
        if isinstance(step.get("contact"), dict) and step["contact"].get("obstacle") == name:
            raise ValueError("The pickup object is carried. It cannot also be a static contact")
    xyz = list(_floats(pickup["xyz"], 3, "pickup xyz"))
    box = scene["obstacles"][name]
    if any(abs(x - c) > length / 2 + box["margin"] + .01
           for x, c, length in zip(xyz, box["center"], box["size"], strict=True)):
        raise ValueError("The pickup grasp point is outside the protected object's grasp region")
    return dict(name=name, xyz=xyz, arm=side, opening=opening_for_gap(width))


def layout_report(support, result, scene, fixed_segments, pickup=None):
    """Expose useful hypotheses separately from the current executable geometry."""
    layouts = [dict(**geometry, route=path) for geometry, path in
               zip(result["layout_geometry"], result["routes"], strict=True)]
    members = {support} if isinstance(support, str) else set(support)
    obstacles = [name for name in scene["obstacles"] if name not in members]
    payloads = list(scene["payloads"])
    coverage = dict(other_obstacles=obstacles, payload_arms=payloads, fixed_segments=fixed_segments)
    if pickup:
        name, arm = pickup["name"], pickup["arm"]
        coverage.update(pickup=name, pickup_verified=False,
                        carry_obstacles=[n for n in obstacles if n != name],
                        payload_arms=[*payloads, arm], starts_at="pickup_exit")
    slide = any(row["sweep"].get("slide") for row in layouts)
    if not obstacles and not slide:
        for row in layouts:
            row["sweep"]["scope"] = "table edges only"
    # The current position needs no relocation. Adjacent padded boxes can overlap.
    # Report the combined geometric result on the row, without changing the
    # individual route and sweep diagnostics or authorizing a physical move.
    usable = []
    for i, row in enumerate(layouts):
        path = row["route"]
        passed = bool((i == 0 or row["sweep"]["clear"])
                      and path["feasible"] and path["predicted_reached"])
        row["candidate_feasible"] = passed
        row["shift_feasible"] = i != 0 and passed
        if passed:
            usable.append(i)
    shifts = [i for i in usable if i != 0]
    baseline = 0 in usable
    if slide:
        advice = ("Index 0 is stationary. Only passing shifts can be tested. Verify actual travel."
                  if shifts else "No slide passes. Check the shifted sweep, path and finger contact.")
    elif len(layouts) == 1 and baseline:
        advice = "Route passes with the support stationary. No slide was tested."
    elif baseline and not shifts:
        advice = "Only the stationary route passes. No tested shift clears both sweep and route."
    elif baseline:
        advice = "Current route passes for the modelled scene. Check access and visibility."
    elif usable:
        advice = ("Only shifted work routes pass. Check relocation before adding a transfer. "
                  "Remeasure and preview again after moving.")
    elif all(row["route"].get("failed_segment", fixed_segments) < fixed_segments for row in layouts):
        advice = "Every route fails before the destination. Fix the common pickup exit or approach first."
    elif pickup and len({(r["route"].get("collision") or {}).get("obstacle") for r in layouts}) == 1 and all(
            r["route"].get("collision") for r in layouts):
        advice = "Same obstacle on all routes. Change pickup clearance or retreat before crossing the workspace."
    else:
        advice = "No tested layout cleared both checks. Inspect blockers or change the grasp or route."
    if not slide and not pickup and not fixed_segments and not payloads:
        advice += " From current hands without a payload box. Include the pickup exit to compare transport."
    if pickup:
        advice += " Transport starts at the exit. Verify pickup and clearance to that pose separately."
    return dict(support=support, baseline_feasible=baseline, any_shift_feasible=bool(shifts),
                passing_shift_indices=shifts, passing_indices=usable, relocation_verified=False,
                coverage=coverage, layouts=layouts, advice=advice)
