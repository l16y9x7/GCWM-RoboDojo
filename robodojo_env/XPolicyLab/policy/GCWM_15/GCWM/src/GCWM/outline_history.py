"""Pair a visible, stationary head outline with a previously delivered wrist view."""

import numpy as np

from .outline_memory import _associate
from .outline_stereo import _UNAVAILABLE, _match

_HEAD = "cam_head"
_WRISTS = ("cam_left_wrist", "cam_right_wrist")
_CACHE = object()  # private to the caller's ephemeral image batch


def _since(robot, source, step):
    """Stay within the same graph object and uninterrupted placement."""
    memory = robot._ledger.memory
    if not memory.lite_mode or memory.step != step:
        return step
    link = _associate(memory, source, {}, None)
    if not link:
        return step
    oid, _ = link
    name = next(k for k, owner in memory.owners.items() if owner == oid)
    registration = memory._facts["proxy/" + name]["event_id"]
    lower = memory._events[int(registration[1:]) - 1]["step"]
    if memory._facts.get("outline/" + oid, {}).get("status") == "needs_review":
        return step
    # A gripper can touch a fixture without ever holding it. A new physical
    # contact invalidates that fixture's old views, even if the box survives.
    for record in reversed(getattr(robot._ledger, "records", ())):
        if not record.stateful or record.env_steps == 0:
            continue
        when = record.summary.get("step")
        if type(when) is not int:
            return step
        if when <= lower:
            break
        contact = record.kwargs.get("contact") or {}
        if (
            not record.ok
            or record.summary.get("collision")
            or record.summary.get("grasp_alerts")
            or memory.lookup(contact.get("obstacle"), part=True) == oid
        ):
            return when
    return lower


def _compare_edges(now, then, pixels, normals):
    """The same signed edges must be present at the same fixed-camera pixels."""
    import cv2

    if then.shape != now.shape or then.dtype != np.uint8:
        return None
    # A narrow profile detects a shifted rim even when the background and
    # foreground have not changed colour. Require support around the outline.
    locations = pixels + np.arange(-2, 3)[:, None, None] * normals
    xy = locations[..., ::-1].astype(np.float32)

    def profile(rgb):
        return cv2.remap(rgb, xy, None, cv2.INTER_LINEAR).astype(float)

    a, b = profile(now), profile(then)
    contrast = np.linalg.norm(a[-1] - a[0], axis=1)
    delta = np.linalg.norm(a - b, axis=2).max(axis=0)
    informative = contrast > 40
    agree = informative & (delta < np.maximum(22, contrast * 0.28))
    if (
        agree.mean() >= 0.5
        and agree.sum() >= 0.8 * informative.sum()
        and all(chunk.any() for chunk in np.array_split(agree, 6))
    ):
        return True, None
    return False, informative & ~agree


def _occluded(robot, cache, when, primary, pixels, changed):
    """The last head frame may be obscured by the very wrist that saw the face."""
    from .hosts.robodojo_sight import robot_pixels

    if changed.mean() < 0.5:
        return False
    # Do not infer a clear line of sight when the intervening motion is
    # unknown, still manipulating a load, or trying to establish contact.
    last = next((r for r in reversed(robot._ledger.records) if r.stateful), None)
    if (
        last is None
        or last.tool not in ("move_both", "move_pose")
        or last.summary.get("step") != when + 1
        or not last.summary.get("reached")
        or not last.env_steps
        or last.kwargs.get("contact")
        or last.kwargs.get("loaded_arms")
        or robot._ledger.memory._holds
    ):
        return False
    key = ("arm_mask", when)
    if key not in cache:
        try:
            state = robot._backend._capture.records[when]["state"]
            cache[key] = robot_pixels(primary, state, between=False, scale=1.0)
        except _UNAVAILABLE:
            return False
    r, c = np.rint(pixels[0, changed]).astype(int).T
    return cache[key][r, c].mean() >= 0.95


def _ranked(robot, step, lower, cache, primary, sweep):
    """Screen by projection before loading any historical image."""
    capture = robot._backend._capture
    views = cache.setdefault("views", {})
    samples = sweep[[len(sweep) // 4, len(sweep) // 2, 3 * len(sweep) // 4]]
    center = samples[1].mean(0)
    ranked = []
    steps = list(range(step - 1, max(lower, step - 12) - 1, -1))
    if lower == 0 and step > 12:
        steps.append(0)
    for when in steps:
        available = capture.delivered_endpoint_cameras(when)
        if _HEAD not in available:
            continue
        for camera in _WRISTS:
            if camera not in available:
                continue
            key = (camera, when)
            if key not in views:
                try:
                    views[key] = robot._view(camera, when)
                except _UNAVAILABLE:
                    views[key] = None
            view = views[key]
            if view is None:
                continue
            row, col, depth = view.project(samples)
            visible = (
                (depth > 0)
                & (row >= 5)
                & (row < view.shape[0] - 5)
                & (col >= 5)
                & (col < view.shape[1] - 5)
            )
            coverage = visible.mean(axis=1).max()
            if coverage < 0.5:
                continue
            a, b = primary.pos - center, view.pos - center
            sine = np.linalg.norm(np.cross(a, b)) / max(1e-9, np.linalg.norm(a) * np.linalg.norm(b))
            if sine > 0.10:
                ranked.append((coverage * sine, when, camera))
    for _, when, camera in sorted(ranked, reverse=True):
        yield when, camera, views[camera, when]


def historical_height(
    robot, step, source, images, primary, pixels, normals, sweep, heights, first, pixel_error_px
):
    """Fallback only. Never settle a disagreement between current cameras."""
    if step <= 0 or source[3][0] != _HEAD:
        return None
    lower = _since(robot, source, step)
    if lower >= step:
        return None
    cache = images.setdefault((_CACHE, step), {"bounds": {}})
    # The fixed head must be the primary camera. An equal numeric mark in a
    # different camera, sweep or pixel budget cannot use this fit.
    identity = (lower, source[2]["z"], source[3][1].tobytes(), len(heights), pixel_error_px)
    if identity in cache["bounds"]:
        return cache["bounds"][identity]

    def image(camera, when):
        if (camera, when) not in cache:
            try:
                cache[camera, when] = robot.image(camera, step=when)
            except _UNAVAILABLE:
                cache[camera, when] = None
        return cache[camera, when]

    results = []
    used = []
    for when, camera, view in _ranked(robot, step, lower, cache, primary, sweep):
        if len(used) >= 3:
            break
        if any(np.linalg.norm(view.pos - pos) < 0.01 for pos in used):
            continue
        used.append(view.pos)
        prior = image(_HEAD, when)
        if prior is None:
            continue
        comparison = _compare_edges(images[_HEAD], prior, pixels, normals)
        if comparison is None:
            continue
        stable, changed = comparison
        if not stable and (
            when != step - 1 or not _occluded(robot, cache, when, primary, pixels, changed)
        ):
            continue
        other = image(camera, when)
        if (
            other is not None
            and other.shape == (*view.shape, 3)
            and other.dtype == np.uint8
            and not np.array_equal(prior, other)
            and not np.array_equal(images[_HEAD], other)
        ):
            eps = max(2.0, pixel_error_px)
            match = _match(
                view,
                lambda rgb=other: rgb,
                sweep,
                heights,
                primary,
                first,
                eps,
                obscured=not stable,
            )
            if match:
                # Keep all per-camera fit criteria. Separately budget one
                # pixel of registration drift, two without a common head edge.
                drift = 1 if stable else 2
                match["z_error_mm"] = round(match["z_error_mm"] * (1 + drift / eps), 2)
                results.append(
                    dict(
                        camera=camera,
                        source="historical_wrist",
                        step=when,
                        prior_head="stable" if stable else "arm_occlusion",
                        **match,
                    )
                )
    best = None
    if results and max(r["z"] - r["z_error_mm"] / 1000 for r in results) <= min(
        r["z"] + r["z_error_mm"] / 1000 for r in results
    ):
        best = min(results, key=lambda result: result["z_error_mm"])
    cache["bounds"][identity] = best
    return best
