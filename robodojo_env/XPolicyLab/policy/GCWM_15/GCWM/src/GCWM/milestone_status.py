"""Shared by the policy host and the episode-local harness."""

_ALIASES = {
    "not_started": "pending",
    "in_progress": "active",
    "failed": "active",
    "blocked": "active",
    "confirmed": "completed",
}


def milestone_status(value):
    key = str(value).strip().lower().replace(" ", "_")
    status = _ALIASES.get(key, key)
    if status not in {"pending", "active", "completed"}:
        raise ValueError("milestone status must be pending, active or completed")
    return status


def milestone_summary(item):
    """Keep reviewers and the planner on the same object IDs, including legacy plans."""
    return {
        "id": item["id"],
        "target": item.get("target") or item.get("name", ""),
        "evidence": item.get("evidence", ""),
        "status": milestone_status(item.get("status", "pending")),
        **({"refs": item["refs"]} if item.get("refs") else {}),
    }


def lite_goal_id(current, statuses):
    """Prefer the selected outcome. Never guess between interchangeable IDs."""
    unfinished = [mid for mid, status in statuses.items() if status != "completed"]
    if current in unfinished:
        return current
    active = [mid for mid in unfinished if statuses[mid] == "active"]
    choices = active or unfinished
    return choices[0] if len(choices) == 1 else None


def next_after(current, remaining, parents):
    """Default successor and whether to resume a prerequisite chain. Preserve plan order."""
    parent = parents.get(current)
    if parent not in remaining:
        return next(iter(remaining), None), False
    seen = set()
    while parent not in seen:
        seen.add(parent)
        child = next((mid for mid in remaining if parents.get(mid) == parent), None)
        if child is None:
            return parent, True
        parent = child
    # A malformed cyclic plan has no well-defined successor.
    return None, False


def reopen_milestones(plan, items, detail, *, select=True):
    """A manual correction takes priority. Automatic expiry preserves unrelated work."""
    select = select or plan.get("next_id") is None
    for item in items:
        # Deferred end-state checks do not own an arm in a paired motion.
        item["status"] = "active" if select else "pending"
        item.pop("acceptance", None)
        item["recheck"] = detail
    plan.setdefault("notes", []).append({"recheck_ids": [m["id"] for m in items], **detail})
    if select:
        plan["next_id"], plan["next"] = items[0]["id"], items[0]["name"]


def review_reason(milestone):
    """Keep unsuccessful checks visible independently of plan progress."""
    if (milestone.get("verification") or {}).get("acceptance"):
        return None  # The review already supplied a decision and next observation for this check.
    if (milestone.get("verification") or {}).get("ok") is False:
        return "failed"
    reason = milestone.get("issue") or milestone.get("status")
    return reason if reason in ("failed", "blocked") else None


def number_milestones(plan):
    """Give older plans stable IDs in registration order, preserving existing IDs."""
    items = plan.get("milestones", [])
    used = {item["id"] for item in items if "id" in item}
    number = 1
    for item in items:
        if "id" not in item:
            while number in used:
                number += 1
            item["id"] = number
            used.add(number)
    return plan


def find_milestone(plan, ref):
    """Accept a numeric ID or an existing name, including names that contain digits."""
    items = number_milestones(plan).get("milestones", [])
    field = "id" if type(ref) is int else "name"
    matches = [item for item in items if item.get(field) == ref]
    if len(matches) > 1:
        raise ValueError(f"ambiguous milestone {ref!r}, use its integer id")
    return matches[0] if matches else None
