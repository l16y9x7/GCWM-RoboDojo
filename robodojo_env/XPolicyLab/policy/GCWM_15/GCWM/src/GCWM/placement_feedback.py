"""One optional spacing check as a released object becomes visible again."""
import re

import numpy as np

from . import views
from .completion_memory import _key
from .outline_memory import _anchors
from .outline_geometry import compare_outlines
from .outline_vision import _compatible_rim, _face_window, _source
from .placement import edge_requirement


def _relation(goal, boxes):
    # An intermediate set-down may be near the reference along the wrong axis.
    # Use proxies only to select an appropriate crop and a plausible relation.
    a, b = boxes
    offset = np.array(b["center"][:2]) - a["center"][:2]
    extent = (np.array(a["size"][:2]) + b["size"][:2]) / 2
    target = goal["target"]
    lateral = re.search(r"\b(?:left|right) of\b|左侧|右侧|左边|右边", target, re.I)
    longitudinal = re.search(r"\b(?:behind|in front of)\b|前方|后方|前侧|后侧", target, re.I)
    if lateral and longitudinal:
        return
    axis = 0 if lateral else 1 if longitudinal else int(np.argmax(abs(offset)))
    if abs(offset[1 - axis]) >= extent[1 - axis] or offset[axis] == 0:
        return
    return np.eye(2)[axis] * np.sign(offset[axis])


def _boundary(robot, step, images, box, axis):
    center, size = np.asarray(box["center"]), np.asarray(box["size"])
    camera = "cam_head"
    view = robot._view(camera, step)
    for rim in (True, False):
        if rim and min(size[:2]) < 0.8 * max(size[:2]):
            continue
        window = _face_window(view, center, size, round_face=rim)
        if not window:
            continue
        roi, z = window
        # A silhouette may come from *any* height on the object.
        dz = box.get("margin", 0) + (0 if rim else size[2] / 2)
        spec = dict(roi=roi, z=z, z_error_mm=1000 * dz, shape="circle" if rim else "silhouette")
        try:
            source = _source(robot, step, spec, camera, 2., images, axis)
        except ValueError:
            continue
        xy, _, info = source[:3]
        if rim:
            if _compatible_rim(info, center[:2], size[:2].mean()):
                return source
        else:
            # Reject adjacent components, partial outlines behind the wrist
            # and obvious mismatches. Never substitute the box for missing pixels.
            span = np.ptp(xy, axis=0)
            shift = abs((xy.max(axis=0) + xy.min(axis=0)) / 2 - center[:2])
            if (np.all(abs(span - size[:2]) <= .4 * size[:2])
                    and np.all(shift <= .1 * size[:2] + box.get("margin", 0))):
                return source
    raise ValueError("No isolated boundary consistent with the object")


def _estimate(robot, step, image, boxes, axis, limits):
    images = {"cam_head": np.asarray(views._rgb(image))}
    a, b = [_boundary(robot, step, images, box, axis) for box in boxes]
    result = compare_outlines(a[0], b[0], error_mm=a[1] + b[1], axis=axis,
                              limits_mm=limits, axis_error_mm=a[4] + b[4])
    # Nearest point and projected separation can disagree on extended objects.
    # Do not infer which one an ambiguous placement instruction means.
    near, error = result["edge_gap_mm"], result["error_mm"]
    low, high = limits
    safe = ((low is None or near - error > low) and (high is None or near + error < high))
    if result["spacing"] == "within" and safe:
        return
    projected, tol = result["axis_gap_mm"], result["axis_error_mm"]
    outside = ((low is not None and max(near + error, projected + tol) < low)
               or (high is not None and min(near - error, projected - tol) > high))
    return dict(
        source="cam_head, assumed heights", axis="xy"[int(np.argmax(abs(axis)))],
        axis_gap_mm=round(projected, 2), axis_error_mm=round(tol, 2),
        nearest_mm=round(near, 2), error_mm=round(error, 2),
        status="outside_estimate" if outside else "uncertain",
        next="Check the intended edges from another view while nearby. Adjust toward mid-range only if confirmed off.",
    )


def _released(memory, arm, observation):
    op = memory._facts.get("operation/" + arm, {})
    return (arm not in memory._holds and op.get("cycle") == observation["cycle"]
            and op.get("entity") == observation["entity"]
            and op.get("status") in ("fully_open", "withdrawn"))


def spacing_after_release(robot, actions, frame, retry):
    """Read just the outgoing endpoint. Allow one new view after occlusion."""
    memory = robot._ledger.memory
    step = memory.step
    pending = dict(retry or {})
    for record in actions:
        for arm, obs in (record.summary.get("release_observation") or {}).items():
            pending.pop(arm, None)
            op = memory._facts.get("operation/" + arm, {})
            if (record.ok and obs["status"] != "contradicted" and _released(memory, arm, obs)
                    and (op["status"] == "withdrawn" or op["step"] < record.summary["step"])):
                # watch_release emits another sample only on opening or retreat.
                pending[arm] = (obs, None)
    if not pending or not frame or frame["step"] != step or "cam_head" not in frame["images"]:
        return [], {}
    anchors = dict(_anchors(memory))
    notices, again = [], {}
    for arm, (obs, previous) in pending.items():
        if not _released(memory, arm, obs):
            continue
        goals = [(g, limits) for g in memory._goals.values()
                 if g["status"] == "active" and obs["entity"] in g["refs"]
                 and (limits := edge_requirement(g, ""))]
        if len(goals) != 1:
            continue
        (goal, limits), = goals
        refs = goal["refs"]
        key = _key(refs, limits)
        if previous and (step != previous[0] + 1 or previous[1] != key):
            continue
        if (not all(ref in anchors for ref in refs)
                or memory._recent_spacing.get(key, {}).get("step") == step):
            continue
        boxes = [anchors[ref] for ref in refs]
        axis = _relation(goal, boxes)
        if axis is None:
            continue
        try:
            check = _estimate(robot, step, frame["images"]["cam_head"], boxes, axis, limits)
        except (ValueError, OSError):
            if previous:
                continue
            again[arm] = (obs, (step, key))
            check = dict(status="occluded_or_ambiguous", next="Check the gap once clear, before moving away.")
        if check:
            notices.append(dict(advisory=True, step=step, refs=refs, limits_mm=limits, **check))
    return notices, again
