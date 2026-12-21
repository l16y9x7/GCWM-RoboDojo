"""Optional live correlation between model calls, geometric decisions and graph deltas."""

from hashlib import sha256
import json
from pathlib import Path
from time import time


class IterationAudit:
    """All inputs are local to this policy episode. Nothing here authorizes a motion."""

    def __init__(self, directory):
        self.path = Path(directory) / "iteration.live.jsonl"
        self.written = 0

    def log(self, memory, kind, **data):
        # Emit changed facts once. In-flight diagnostics survive hard termination.
        changes = memory._changes[self.written:]
        event = dict(kind=kind, wall_time=time(), snapshot_id=memory.version, endpoint=memory.step,
                     current=memory._current, **data)
        if changes:
            event.update(deltas=changes)
        with self.path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, default=str, separators=(",", ":")) + "\n")
        self.written += len(changes)

    @staticmethod
    def conflict(memory, decision, record, *, approved_home=False):
        if (decision.get("call_index") != record.index
                or decision.get("snapshot_id") != memory.version):
            return "The action and graph snapshot disagree. Read the current state and plan."
        # Explicit dual-arm work may span two different unfinished goals.
        assigned = decision.get("assignments") or {}
        current = decision.get("milestone_id")
        if not assigned and current != memory._current:
            return "Plan selection and graph goal disagree. Check plan.show(compact=True) before moving."
        selected = set(assigned.values()) if assigned else {current}
        if not assigned and current is None:
            # Home, release and other cleanup can be required after the last goal.
            if approved_home or not any(g["status"] != "completed" for g in memory._goals.values()):
                return None
            return "Select the next unfinished milestone before moving."
        refs = decision.get("milestone_refs") or {}
        known = set(memory.entities.values()) | {"@left", "@right"}
        for mid in selected:
            goal = memory._goals.get(mid)
            if (not goal or not refs.get(mid) or refs[mid] != goal["refs"]
                    or not memory._nodes(refs[mid]) <= known):
                return "Motion has no matching graph goal. Check plan.show(compact=True) and object refs."
            if goal["status"] == "completed" and (assigned or any(
                    g["status"] != "completed" for g in memory._goals.values())):
                return "The selected milestone is complete. Choose an unfinished goal."
        return None

    def before_motion(self, ledger, record):
        memory = ledger.memory
        decision = memory._decisions[-1] if memory._decisions else {}
        # Only _give_up can issue home outside Python, after review approval.
        approved_home = (ledger.current_cell is None and record.tool == "home"
                         and ledger._context.get("tool") in ("give_up", "finish"))
        issue = self.conflict(memory, decision, record, approved_home=approved_home)
        # Lite tracks conflicting attribution without making the optional audit
        # a second source of motion permissions.
        advisory = bool(issue and memory.lite_mode)
        kind = "warning" if advisory else "rejected" if issue else "check"
        self.log(memory, kind, cell=ledger.current_cell,
                 call_index=record.index, tool=record.tool, decision=decision, issue=issue,
                 approved_home=approved_home)
        return None if advisory else issue

    def preview(self, ledger, record, payload):
        # Do not infer that a pass for one candidate applies to an arbitrary request.
        rows = payload.get("routes", [payload])
        checks = [{k: row[k] for k in (
            "feasible", "predicted_reached", "failed_stage", "failed_segment", "reason", "collision",
            "grasp_constraints",
            "status", "release_ready", "insert_ready", "scope", "release_checked", "geometry_feasible",
            "slide", "slide_segments", "edge_checked", "next_approach_checked",
        ) if k in row} for row in rows if isinstance(row, dict)]
        self.log(ledger.memory, "preview", cell=ledger.current_cell, call_index=record.index,
                 tool=record.tool, candidates=checks)

    def reply(self, ledger, request, call_id, tool, args, result):
        fields = result.result
        pause = fields.get("motion_pause") or {}
        error = fields.get("error") or fields.get("exception") or pause.get("reason")
        if result.preview_stall:
            error = error or "blocked_preview_streak"
        self.log(ledger.memory, "reply", request=request, call_id=call_id, tool=tool,
                 cell=fields.get("cell"), issue=str(error).strip()[-550:] if error else None,
                 code_sha256=sha256(str(args.get("code", "")).encode()).hexdigest(),
                 pause=pause.get("kind"), review=fields.get("execution_review"),
                 notices=fields.get("scene_memory", {}).get("updates"))
