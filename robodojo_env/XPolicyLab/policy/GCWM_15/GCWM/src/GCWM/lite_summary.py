"""Bounded, read-only Lite handoff from actor-visible events and GCWM-Mem."""

from __future__ import annotations

import json


# Optional metadata on the existing Lite Python call. No new tool or model turn.
STRATEGY_FIELD = {
    "type": "string",
    "maxLength": 3200,
    "description": (
        "Replace your strategy note in 2-3 short sentences. Keep the goal, approach, "
        "ruled-out options, open questions and next action. Plans are tentative. "
        "Omit when unchanged. Max 800 tokens."
    ),
}


def _json(text):
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return {}
    try:
        item = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return item if isinstance(item, dict) else {}


def _records(value):
    if isinstance(value, dict):
        yield value
    elif isinstance(value, list):
        yield from (item for item in value if isinstance(item, dict))


def _short(value, limit=190):
    if not isinstance(value, str):
        value = json.dumps(value, separators=(",", ":"), ensure_ascii=False,
                           default=lambda _: "<value>")
    text = " ".join(value.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _fields(item, keys):
    return {k: item[k] for k in keys.split() if k in item}


def _graph(toolkit, objects):
    """Snapshot the ledger without registering reads, consuming notices or polling the robot."""
    memory = getattr(getattr(getattr(toolkit, "robo", None), "_ledger", None), "memory", None)
    if getattr(memory, "catalog", None) is not None:
        archive = memory.archive()
        active = memory.active_goal
        context = memory.review_context(active)
        yield (f"GCWM-Mem at summary time {memory.version}, step {memory.step}, "
               f"active goal {active} (includes recent turns)")
        if context.get("arms"):
            yield "Last operations " + _short(context["arms"], 360)
        if risk := memory.pose_risk(active):
            yield "Last pose risk " + _short(risk)
        yield "Object IDs " + _short(archive["entities"], 410)
        goals = archive["goals"]
        ordered = sorted(goals, key=lambda m: (m != active, goals[m]["status"] != "active"))

        def goal_line(mid):
            item = goals[mid]
            return f"Plan M{mid} {item['status']} {_short(item['refs'], 60)} {_short(item['target'], 100)}"

        if active in goals:
            yield goal_line(active)
        for center in memory.measured_centers(context["objects"])[:2]:
            yield "Estimated center " + _short(center)
        for key in ("recent_blocks", "strategy_history"):
            if context.get(key):
                yield key + " " + _short(context[key], 260)
        for mid in ordered[:8]:
            if mid != active:
                yield goal_line(mid)
        if reports := context.get("visual_reports"):
            yield "Actor visual reports " + _short(reports, 260)
    elif objects:
        yield "Object IDs " + _short(objects, 410)


def build_summary(messages, *, toolkit=None, strategy=None, graph_lines=None) -> str:
    """Summarise an archived prefix. R counts assistant turns, including multi-call turns."""
    turn = 0
    objects = {}
    events = {}

    def add(kind, value, *, key=None, limit=190):
        text = _short(value, limit)
        bucket = events.setdefault(kind, {})
        bucket[key if key is not None else text] = (turn, f"R{turn} {kind} {text}")

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            turn += 1
            continue
        if msg.get("role") == "user":
            for part in _records(msg.get("content")):
                text = part.get("text")
                if isinstance(text, str) and text.startswith("Milestone "):
                    add("Checkpoint", text, key=text.split(" |", 1)[0], limit=170)
        if msg.get("role") != "tool":
            continue
        result = _json(msg.get("content"))
        scene = _json(result.get("scene_memory"))
        objects.update(_json(scene.get("objects")))
        for item in _records(scene.get("updates")):
            if (item.get("status") == "contradicted" or item.get("closure") == "unconfirmed"
                    or any(item.get(k) for k in ("invalidated", "conflicts", "recovery"))):
                add("Alert", item)
            elif any(k in item for k in ("effect", "withdrawal", "deferred", "repeated")):
                add("Observation", {k: v for k, v in item.items() if k != "next"})
        pause = result.get("motion_pause")
        if motion := _json(result.get("motion")):
            # Projected routes are specific to the pose at which they were tested.
            events.pop("Preview", None)
            if motion.get("grasp_alerts"):
                add("Alert", motion["grasp_alerts"])
            for issue in (*_records(motion.get("earlier_issues")), motion):
                if issue.get("blocked"):
                    fields = _fields(issue, "step arm action reason")
                    if issue is motion and "reason" not in fields:
                        fields["reason"] = _json(pause).get("reason")
                    add("Blocked", fields, key=(str(issue.get("action")), str(issue.get("arm"))), limit=220)
            action = _fields(motion, "step action arm reached blocked milestones holding opening "
                                     "estimated_depth lateral_error")
            add("Motion", action, key=str(motion.get("arm", "both")))
            if motion.get("arms"):
                add("Past arms", _fields(motion, "step arms"), key="last", limit=360)
        if pause and not motion.get("blocked"):
            info = _json(pause)
            add("Paused", _fields(info, "reason action arm step kind") or pause,
                key=(str(info.get("action")), str(info.get("arm"))) if info else None)
        for preview in _records(result.get("preview_history")):
            if preview.get("failed") or preview.get("blocked"):
                add("Preview", _fields(preview, "milestone_id approach failed blocked target "
                                        "last_reason reason"), limit=240)
        if search := _json(result.get("preview_search")):
            add("Preview", _fields(search, "reason candidates_checked blockers last_failure"))

    # A note already in the verbatim suffix needs no second copy. A late
    # strategy change also supersedes every earlier note, even across rebuilds.
    lines = [f"History through R{turn}. Later evidence takes priority. Plan and Checkpoint are actor reports."]
    if strategy and strategy[0] <= turn:
        source, note = strategy
        text = " ".join(note.split())
        # Keep an oversized multilingual note from taking over the next window.
        if len(text.encode("utf-8", "replace")) > 3200:
            text = text.encode("utf-8", "replace")[:3160].decode("utf-8", "ignore") + " [truncated]"
        lines.append(f"Actor strategy R{source} (unverified) " + json.dumps(text, ensure_ascii=False))

    # Budget graph and execution evidence independently of the actor's text.
    remaining = 3800
    if graph_lines is None:
        graph_lines = _graph(toolkit, objects)
    for line in graph_lines:
        cost = len(line.encode("utf-8", "replace")) + 1
        if remaining - cost >= 1800:
            lines.append(line)
            remaining -= cost
    selected = []
    for kind, count in (("Past arms", 1), ("Blocked", 2), ("Alert", 3), ("Paused", 3),
                        ("Motion", 3), ("Observation", 2), ("Checkpoint", 1), ("Preview", 1)):
        latest = events.get(kind, {}).values()
        for event in sorted(latest, key=lambda v: v[0], reverse=True)[:count]:
            if kind == "Preview" and turn - event[0] >= 9:
                continue
            cost = len(event[1].encode("utf-8", "replace")) + 1
            if cost <= remaining:
                selected.append(event)
                remaining -= cost
    return "\n".join(lines + [text for _, text in sorted(selected, key=lambda v: v[0])])
