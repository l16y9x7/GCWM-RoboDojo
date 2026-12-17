"""Bounded, read-only Lite handoff from actor-visible events and GCWM-Mem."""

from __future__ import annotations

import json
import re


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
            yield "Operations " + _short(context["arms"], 360)
        if risk := memory.pose_risk(active):
            yield "Last pose risk " + _short(risk)
        yield "Object IDs " + _short(archive["entities"], 410)
        goals = archive["goals"]
        for mid in sorted(goals, key=lambda m: (m != active, goals[m]["status"] != "active"))[:8]:
            item = goals[mid]
            yield (f"Plan M{mid} {item['status']} {_short(item['refs'], 60)} "
                   f"{_short(item['target'], 100)}")
        for key in ("recent_blocks", "strategy_history", "visual_reports"):
            if context.get(key):
                yield key + " " + _short(context[key], 260)
    elif objects:
        yield "Object IDs " + _short(objects, 410)


def _intent(message):
    """Keep short actor notes, never evaluate code or treat a proposed action as executed."""
    if isinstance(message.get("content"), str) and message["content"].strip():
        return message["content"]
    for call in _records(message.get("tool_calls")):
        args = _json(_json(call.get("function")).get("arguments"))
        code = args.get("code")
        if isinstance(code, str):
            for line in code.splitlines():
                if line.lstrip().startswith("# "):
                    return line.lstrip()[2:]


def build_summary(messages, *, toolkit=None) -> str:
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
            if note := _intent(msg):
                add("Intent", note, limit=140)
            continue
        if msg.get("role") == "user":
            for part in _records(msg.get("content")):
                text = part.get("text")
                if isinstance(text, str) and text.startswith("Milestone "):
                    add("Checkpoint", text, key=text.split(" |", 1)[0], limit=260)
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
        if motion := _json(result.get("motion")):
            if motion.get("grasp_alerts"):
                add("Alert", motion["grasp_alerts"])
            action = _fields(motion, "step action arm reached blocked milestones holding opening "
                                     "estimated_depth lateral_error")
            add("Motion", action, key=str(motion.get("arm", "both")))
            if motion.get("arms"):
                add("Past arms", _fields(motion, "step arms"), key="last", limit=360)
        if pause := result.get("motion_pause"):
            add("Paused", _fields(_json(pause), "reason action arm step kind") or pause)
        elif error := result.get("exception") or result.get("error"):
            add("Error", error)
        for preview in _records(result.get("preview_history")):
            if preview.get("failed") or preview.get("blocked"):
                add("Preview", _fields(preview, "milestone_id approach failed blocked target "
                                        "last_reason reason"), limit=240)
        if search := _json(result.get("preview_search")):
            add("Preview", _fields(search, "reason candidates_checked blockers last_failure"))
        for line in str(result.get("stdout", "")).splitlines():
            if re.search(r"""['"]accepted['"]\s*:\s*(?:True|False|true|false)""", line):
                add("Printed", line)

    # Keep whole lines, prioritising adverse evidence over optional notes. Bound
    # UTF-8 bytes to avoid a runtime tokenizer dependency or splitting characters.
    lines = [
        f"History through R{turn}. Later evidence supersedes older reports. "
        "Intent, checkpoint and printed text are actor reports."
    ]
    remaining = 5000
    for line in _graph(toolkit, objects):
        cost = len(line.encode("utf-8", "replace")) + 1
        if remaining - cost >= 2850:
            lines.append(line)
            remaining -= cost
    selected = []
    for kind, count in (("Alert", 4), ("Paused", 3), ("Past arms", 1), ("Motion", 3),
                        ("Checkpoint", 4), ("Preview", 3), ("Observation", 3),
                        ("Intent", 3), ("Printed", 2), ("Error", 2)):
        latest = events.get(kind, {}).values()
        for event in sorted(latest, key=lambda v: v[0], reverse=True)[:count]:
            cost = len(event[1].encode("utf-8", "replace")) + 1
            if cost <= remaining:
                selected.append(event)
                remaining -= cost
    return "\n".join(lines + [text for _, text in sorted(selected, key=lambda v: v[0])])
