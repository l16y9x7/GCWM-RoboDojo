"""Bounded, read-only Lite handoff from actor-visible events and GCWM-Mem."""

from __future__ import annotations

import ast
import json

# Optional metadata on the existing Lite Python call. No new tool or model turn.
STRATEGY_FIELD = {
    "type": "string",
    "maxLength": 3200,
    "description": (
        "Replace in 2-3 sentences. Keep the current → next milestone plan, clearance, "
        "grip/pose, hand or support needed later, what failed and when to replan. "
        "Tentative. Omit if unchanged. Max 800 tokens."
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


def _code_refs(message):
    """Pointers into the public archive only. A referenced call may never have run."""
    measures = {"locate", "triangulate", "approach_gap", "held_tip"}
    for call in _records(message.get("tool_calls")):
        fn = _json(call.get("function"))
        if fn.get("name") != "python":
            continue
        args = _json(fn.get("arguments"))
        code = args.get("code")
        if not isinstance(code, str):
            continue
        if isinstance(args.get("strategy_memory"), str) and args["strategy_memory"].strip():
            yield "notes"
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            owner, method = node.func.value, node.func.attr
            if not isinstance(owner, ast.Name):
                continue
            if owner.id == "robo" and method in measures:
                yield method
            elif (owner.id, method) in {("plan", "set_next"), ("verify", "check")}:
                yield method


def _current_evidence(ledger, active, step):
    """Only reuse evidence still applicable at the live endpoint, including the verbatim suffix."""
    from .distance_review import _problem
    from .execution_review import current_measurements

    if active is None:
        return
    records = ledger.records
    fits = current_measurements(records, step=step, for_checks=True)
    seen = set()
    for fit in reversed(fits):
        idx = fit["measurement_id"]
        if records[idx].kwargs.get("goal_id") != active or _problem(fit, step):
            continue
        key = json.dumps(_fields(fit, "marks_rc direction"), sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        row = _fields(fit, "measurement_id step gap_m error_m direction")
        yield f"Measured approach_gap M{active} " + _short(row, 260)
        if len(seen) == 2:
            break
    for row in ledger.preview_history.summary(milestone_id=active):
        if row.get("current_state") and row.get("failed"):
            detail = _fields(row, "last_cell approach failed passed last_failed_segment")
            if row.get("last_reason"):
                detail["last_failure_reason"] = _short(row["last_reason"], 150)
            yield f"Route trials M{active} (preview only) " + _short(detail, 300)
            break


def _past_attempts(memory, active, through_cell=None):
    """Keep provenance even on a shared goal. Never promote a prior pose to a current fit."""
    read = getattr(memory, "recent_attempts", None)
    if not read or active is None:
        return
    for row in read(active, limit=3):
        if through_cell is not None and row.get("cell", 0) > through_cell:
            continue  # Already visible in the live suffix.
        fields = _fields(row, "entity subject basis prior_mid prior_refs arm cell step stage feedback "
                             "actor_report gap_mm opening entry_gap_mm pitch yaw roll")
        # Drop optional angles first. Never clip away an unbound subject or feedback.
        if len(_short(fields, 211)) > 210:
            fields = _fields(fields, "entity subject basis prior_mid arm cell stage feedback gap_mm opening")
        yield "Past grip only " + _short(fields, 210)


def _graph(toolkit, objects, through_cell=None):
    """Snapshot the ledger without registering reads, consuming notices or polling the robot."""
    ledger = getattr(getattr(toolkit, "robo", None), "_ledger", None)
    memory = getattr(ledger, "memory", None)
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
        from .lite_lookahead import chain, split_work, window
        ahead = window(memory)
        priority = [g.mid for g in ahead[1:]]
        ordered = sorted(goals, key=lambda m: (m != active, goals[m]["status"] != "active"))

        def goal_line(mid):
            item = goals[mid]
            tag = ""
            if completion := item.get("completion"):
                from .completion_memory import label
                tag = f" [{label(completion)}]"
            elif condition := memory.deferred_goals.pending(mid):
                tag = f" [actor deferred, revisit {condition}]"
            return (f"Plan M{mid} {item['status']}{tag} {_short(item['refs'], 60)} "
                    f"{_short(item['target'], 100)}")

        if active in goals:
            yield goal_line(active)
        if priority:
            yield "Default order (adjustable) " + chain(ahead)
            if roles := split_work(memory):
                yield roles
        for center in memory.measured_centers(context["objects"])[:2]:
            yield "Estimated center " + _short(center)
        yield from _current_evidence(ledger, active, memory.step)
        yield from _past_attempts(memory, active, through_cell)
        for mid in priority:
            yield goal_line(mid)
        for key in ("recent_blocks", "strategy_history"):
            if context.get(key):
                yield key + " " + _short(context[key], 260)
        for mid in ordered[:8]:
            if mid != active and mid not in priority:
                yield goal_line(mid)
        if reports := context.get("visual_reports"):
            yield "Actor visual reports " + _short(reports, 260)
    elif objects:
        yield "Object IDs " + _short(objects, 410)


def build_summary(messages, *, toolkit=None, strategy=None, graph_lines=None, strategy_basis=()) -> str:
    """Summarise an archived prefix. R counts assistant turns, including multi-call turns."""
    turn = 0
    cells = 0
    objects = {}
    events = {}
    refs = {}

    def add(kind, value, *, key=None, limit=190):
        text = _short(value, limit)
        bucket = events.setdefault(kind, {})
        bucket[key if key is not None else text] = (turn, f"R{turn} {kind} {text}")

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            turn += 1
            cells += sum(_json(call.get("function")).get("name") == "python"
                         for call in _records(msg.get("tool_calls")))
            for label in sorted(set(_code_refs(msg))):
                refs.setdefault(label, []).append(turn)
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
        loss_arms = set()
        for item in _records(scene.get("updates")):
            if loss := _json(item.get("lost_pick")):
                loss_arms.add(loss.get("arm"))
                fields = _fields(loss, "entity arm mid step reason gap_mm before_loss_gap_mm close_gap_mm "
                                       "entry_gap_mm entry_command close_tcp_m")
                add("Alert", {"lost_pick": fields}, limit=300)
            elif prior := _json(item.get("previous_attempt")):
                fields = _fields(prior, "mid arm entity outcome stage trial_lift close_gap_mm "
                                        "estimated_close_width_mm entry_command")
                add("Observation", {"previous_attempt": fields},
                    key=("attempt", prior.get("arm")), limit=235)
            elif item.get("reported_without_matching_loss"):
                add("Observation", _fields(item, "grasp_loss_on reported_without_matching_loss"))
            elif (item.get("status") == "contradicted" or item.get("closure") == "unconfirmed"
                    or any(item.get(k) for k in ("invalidated", "conflicts", "recovery"))):
                add("Alert", item)
            elif "return_when" in item or "revisit_once" in item:
                # The current graph owns live conditions. Past prompts can outlive
                # the report they refer to, including after a target was revised.
                continue
            elif any(k in item for k in ("effect", "withdrawal", "deferred", "repeated")):
                add("Observation", {k: v for k, v in item.items() if k != "next"})
        pause = result.get("motion_pause")
        if motion := _json(result.get("motion")):
            # Projected routes are specific to the pose at which they were tested.
            events.pop("Preview", None)
            if alerts := motion.get("grasp_alerts"):
                if loss_arms and isinstance(alerts, dict):
                    alerts = {arm: a for arm, a in alerts.items()
                              if arm not in loss_arms or _json(a).get("kind") != "gap_collapse"}
                if alerts:
                    add("Alert", alerts)
            for issue in (*_records(motion.get("earlier_issues")), motion):
                if issue.get("blocked"):
                    fields = _fields(issue, "frame_step step arm action reason")
                    if issue is motion and "reason" not in fields:
                        fields["reason"] = _json(pause).get("reason")
                    key = (str(issue.get("action")), str(issue.get("arm")))
                    add("Blocked", fields, key=key, limit=220)
            action = _fields(motion, "frame_step step action arm reached blocked milestones holding opening "
                                     "estimated_depth_m lateral_error_m estimated_depth lateral_error")
            add("Motion", action, key=str(motion.get("arm", "both")))
            if motion.get("arms"):
                add("Past arms", _fields(motion, "frame_step step arms"), key="last", limit=360)
        if pause and not motion.get("blocked"):
            info = _json(pause)
            add("Paused", _fields(info, "reason action arm step kind") or pause,
                key=(str(info.get("action")), str(info.get("arm"))) if info else None)
        # No attempt counts or collision verdicts from an older pose. Keep
        # their round numbers even after a move, for targeted retrieval.
        if result.get("preview_search") or result.get("preview_history"):
            if turn not in refs.get("preview", ()):
                refs.setdefault("preview", []).append(turn)
        for preview in _records(result.get("preview_history")):
            if preview.get("failed") or preview.get("blocked"):
                add("Preview", _fields(preview, "milestone_id approach failed passed blocked "
                                        "last_failure_reason last_reason reason target"), limit=240)
        if search := _json(result.get("preview_search")):
            add("Preview", _fields(search, "reason candidates_checked blockers last_failure"))

    # A note already in the verbatim suffix needs no second copy. A late
    # strategy change also supersedes every earlier note, even across rebuilds.
    lines = [f"History through R{turn}. Later evidence takes priority. "
             "Plan and Checkpoint are actor reports."]
    if strategy and strategy[0] <= turn:
        source, note = strategy
        text = " ".join(note.split())
        # Keep an oversized multilingual note from taking over the next window.
        if len(text.encode("utf-8", "replace")) > 3200:
            text = text.encode("utf-8", "replace")[:3160].decode("utf-8", "ignore") + " [truncated]"
        quoted = json.dumps(text, ensure_ascii=False)
        from .lite_lookahead import strategy_label
        ledger = getattr(getattr(toolkit, "robo", None), "_ledger", None)
        label = strategy_label(strategy_basis, getattr(ledger, "memory", None))
        lines.append(f"Actor strategy R{source} ({label}) " + quoted)

    # Budget graph and execution evidence independently of the actor's text.
    remaining = 3800
    if graph_lines is None:
        graph_lines = _graph(toolkit, objects, through_cell=cells)
    for line in graph_lines:
        cost = len(line.encode("utf-8", "replace")) + 1
        if remaining - cost >= 1800:
            lines.append(line)
            remaining -= cost
    selected = []
    if refs:
        labels = [key + "=" + ",".join(f"R{n}" for n in rounds[-4:])
                  for key, rounds in refs.items()]
        add("Archive", "code/feedback refs only " + " ".join(labels), limit=285)
    ledger = getattr(getattr(toolkit, "robo", None), "_ledger", None)
    live_history = getattr(ledger, "preview_history", None)
    for kind, count in (("Past arms", 1), ("Blocked", 2), ("Alert", 3), ("Paused", 3),
                        ("Archive", 1), ("Motion", 3), ("Observation", 2),
                        ("Checkpoint", 1), ("Preview", 1)):
        latest = events.get(kind, {}).values()
        for event in sorted(latest, key=lambda v: v[0], reverse=True)[:count]:
            if kind == "Preview" and (live_history is not None or turn - event[0] >= 9):
                continue
            cost = len(event[1].encode("utf-8", "replace")) + 1
            if cost <= remaining:
                selected.append(event)
                remaining -= cost
    return "\n".join(lines + [text for _, text in sorted(selected, key=lambda v: v[0])])
