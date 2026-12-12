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
    """Expose the same four fields to the planner and reviewers, including older plans."""
    return {
        "id": item["id"],
        "target": item.get("target") or item.get("name", ""),
        "evidence": item.get("evidence", ""),
        "status": milestone_status(item.get("status", "pending")),
    }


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
