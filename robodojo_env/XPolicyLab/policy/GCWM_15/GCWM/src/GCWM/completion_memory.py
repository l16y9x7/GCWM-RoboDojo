"""Lite outcome provenance. Neither an approval rule nor a motion guard."""

from collections import defaultdict
from copy import deepcopy
from math import isfinite


def completion(item, review):
    """The actor's claim, a numeric check and an outline hypothesis are distinct."""
    source = "independent_review" if review.get("source") == "independent_verification" else "self_report"
    result = dict(source=source, step=review.get("step"))
    from .placement import edge_requirement

    if limits := review.get("edge_limits_mm") or edge_requirement(item, ""):
        result["required_mm"] = list(limits)
    warning = review.get("spacing_warning")
    if warning:
        result["geometry"] = "uncertain" if "overlaps a limit" in warning else "missing"
    elif review.get("distances") or any(
        isinstance(c, dict) and c.get("status") == "within" for c in review.get("checks", ())
    ):
        result["geometry"] = "measured"
    elif result.get("required_mm") or review.get("outline_advice"):
        result["geometry"] = "missing"
    note = review.get("outline_advice")
    if isinstance(note, dict):
        result["outline"] = dict(
            step=review.get("step"),
            status=(note.get("spacing_review") or {}).get("status")
            or note.get("spacing") or note.get("containment", "unknown"),
        )
    return result


def label(result):
    text = "independent review" if result["source"] == "independent_review" else "self-report"
    geometry = result.get("geometry")
    if geometry:
        text += ", " + {"measured": "numeric check within limits", "missing": "no verified measurement",
                        "uncertain": "measurement touches limit"}[geometry]
    if note := result.get("outline"):
        text += f", outline estimate {note['status']} at step {note['step']}"
    return text


def _key(refs, limits):
    if not (isinstance(refs, (list, tuple)) and len(refs) == 2
            and all(isinstance(x, str) and x for x in refs) and refs[0] != refs[1]
            and isinstance(limits, (tuple, list)) and len(limits) == 2
            and any(v is not None for v in limits)
            and all(v is None or (type(v) in (int, float) and isfinite(v)) for v in limits)):
        return
    return tuple(sorted(refs)), tuple(None if v is None else round(v, 6) for v in limits)


def _group(rows, step):
    groups = defaultdict(list)
    for row in rows:
        if row.get("step") != step or row.get("status") != "conditional":
            continue
        sources = row.get("sources") or ()
        review = row.get("spacing_review") or {}
        key = _key([s.get("object_id") for s in sources], review.get("required_mm"))
        if key and review.get("status") in ("uncertain", "outside", "within"):
            groups[key].append(review)
    for key, items in groups.items():
        # A batch is a set of hypotheses. Do not cherry-pick an outlier.
        states = {r["status"] for r in items}
        note = dict(step=step, status=states.pop() if len(states) == 1 else "uncertain")
        if len(items) == 1 and items[0].get("estimated_mm"):
            note["estimated_mm"] = list(items[0]["estimated_mm"])
        yield key, note


def pair(goal):
    return _key(goal["refs"], goal["completion"].get("required_mm"))


def compare(memory, rows):
    """Track an advisory comparison without revising any checkpoint or decision."""
    changes = {}
    for key, note in _group(rows, memory.step):
        memory._recent_spacing[key] = note
        matches = [g for g in memory._goals.values() if "completion" in g and pair(g) == key]
        if len(matches) != 1:
            continue
        goal, = matches
        mid = goal["milestone_id"]
        info = goal["completion"]
        old = info.get("outline") or {}
        if old == note:
            continue
        info["outline"] = deepcopy(note)
        changes[f"goal/M{mid}"] = goal
        if note["status"] == "within":
            memory._notices.pop(("completion", mid), None)
        elif old.get("status") != note["status"]:
            memory._notices["completion", mid] = dict(
                milestone_id=mid, completion=info["source"], advisory=True,
                required_mm=list(key[1]), outline_estimate=deepcopy(note),
            )
    if changes:
        memory._write("completion_evidence", changes)
