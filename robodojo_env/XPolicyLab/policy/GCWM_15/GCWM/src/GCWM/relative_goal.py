"""Object placement intentions relative to explicitly named scene frames."""

import numpy as np

from .hosts.robodojo_scene import box_axes, payload_axes


def _frame(memory, name, changes):
    """Use the registered reference, never a guessed centre or a stale proxy."""
    key = "proxy/" + name
    proxy = changes.get(key, memory._facts.get(key))
    if (not proxy or proxy.get("status") not in ("estimated", "observed_motion")
            or name in memory.guards or "recheck_offset" in memory.boxes.get(name, {})):
        return None
    # A large measured displacement can fall outside the overlap check used
    # for collision proxies. Never compare a subpart with a whole-object fit.
    position = "position/" + proxy["entity"]
    seen = changes.get(position, memory._facts.get(position))
    if seen and seen.get("prior_bounds"):
        seen = seen["prior_bounds"]
    if (seen and seen["status"] == "measured" and memory.lookup(name) == proxy["entity"]
            and memory._center_disagrees(proxy, seen)):
        return None
    yaw = proxy.get("tracked_yaw_deg", proxy.get("shape", {}).get("yaw_deg", 0.))
    if not np.isfinite(yaw):
        return None
    return np.asarray(proxy["center"]), box_axes(dict(yaw_deg=yaw))


def reference_box(memory, name):
    """For drawing only. Keep the box in its local axes, even after a slide."""
    if not memory.lite_mode or not isinstance(name, str):
        return None
    frame = _frame(memory, name, {})
    if frame is None:
        return None
    center, basis = frame
    proxy = memory._facts["proxy/" + name]
    size = proxy.get("tracked_size", proxy.get("shape", proxy)["size"])
    return dict(center=center.tolist(), axes=basis.tolist(), size=list(size))


def _milestone(memory, subject, reference):
    # A second hand can preview its own placement under another selected goal.
    matches = {}
    for mid, goal in memory._goals.items():
        nodes = memory._nodes(goal["refs"])
        if subject in nodes and goal["status"] != "completed":
            matches[mid] = reference in nodes
    choices = [mid for mid in matches if matches[mid]] or list(matches)
    selected = memory.active_goal
    if selected in choices:
        return selected
    return choices[0] if len(choices) == 1 else None


def _world(intent, frame):
    if frame is None:
        return dict(status="needs_review")
    center, axes = frame
    return dict(status="planned",
                target_center_m=(center + axes @ intent["local_center_m"]).round(10).tolist(),
                target_axes=(axes @ intent["local_axes"]).round(10).tolist())


def remember(memory, name, relative_to, center, axes):
    entity, other = memory.owners.get(name), memory.owners.get(relative_to)
    if not entity or not other or entity == other or center is None:
        return False
    frame = _frame(memory, relative_to, {})
    if frame is None:
        return False
    try:
        rotation = payload_axes(axes)
    except ValueError:
        return False
    origin, basis = frame
    intent = dict(entity=entity, other=other, relative_to=relative_to,
                  milestone_id=_milestone(memory, entity, other),
                  local_center_m=(basis.T @ (center - origin)).round(10).tolist(),
                  local_axes=(basis.T @ rotation).round(10).tolist())
    intent.update(_world(intent, frame))
    key = "placement/" + entity
    prior = memory._facts.get(key, {})
    if any(prior.get(k) != value for k, value in intent.items()):
        memory._write("placement_intent", {key: intent})
        memory._placement_keys.add(key)
    memory._notices.pop(key, None)
    return True


def refresh(memory, changes):
    """Apply changes to the reference frame, without modifying any physical state."""
    for key in sorted(memory._placement_keys):
        if key in changes:
            continue
        old = memory._facts[key]
        goal = f"goal/M{old['milestone_id']}"
        if goal in changes:
            new = changes[goal]
            if (not new or new["status"] == "completed"
                    or any(new[k] != memory._facts[goal][k] for k in ("target", "refs"))):
                changes[key] = None
                memory._placement_keys.remove(key)
                memory._notices.pop(key, None)
                continue
        ref = old["relative_to"]
        geometry = ("proxy/", "guard/", "boundary/")
        if ((changes.get("position/" + old["other"]) or {}).get("status") != "measured"
                and not any(prefix + ref in changes for prefix in geometry)):
            continue
        frame = _frame(memory, ref, changes) if memory.owners.get(ref) == old["other"] else None
        target = _world(old, frame)
        if all(old.get(k) == v for k, v in target.items()):
            continue
        changes[key] = dict(target, **{k: old[k] for k in (
            "entity", "other", "relative_to", "milestone_id", "local_center_m", "local_axes")})
        # A prior vertical-setdown suggestion points to an absolute destination.
        # Never replay it after the corresponding reference changed.
        prior = memory._transport_intent
        if prior and memory.lookup(prior[1], part=True) == old["entity"]:
            memory._transport_intent = None
        notice = dict(placement=old["entity"], relative_to=ref)
        if frame is None:
            notice["next"] = "Refresh the reference pose and replan placement."
        else:
            notice.update(target_center_m=target["target_center_m"],
                          next="Reference changed. Replan placement and exit.")
        memory._notices[key] = notice
