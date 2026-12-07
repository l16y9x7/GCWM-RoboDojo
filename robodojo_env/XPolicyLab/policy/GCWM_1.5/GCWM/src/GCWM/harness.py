"""Episode-local plan and evidence helpers exposed to model-written code."""

from __future__ import annotations

import textwrap
from pathlib import Path


HARNESS_FILES = {
    "harness/failed_approaches.json": "{}\n",
    "harness/status.py": Path(__file__).with_name("milestone_status.py").read_text(encoding="utf-8"),
    "harness/__init__.py": textwrap.dedent(
        '''\
        """Persistent Plan-Execute-Verify state for one episode."""
        from .plan import Plan
        from .verify import Verify

        __all__ = ["Plan", "Verify"]
        '''
    ),
    "harness/events.py": textwrap.dedent(
        '''\
        from __future__ import annotations

        _sink = None

        def bind(callback):
            global _sink
            _sink = callback

        def emit(kind, payload):
            if _sink is None:
                return None
            try:
                checkpoint = _sink(kind, payload)
                if isinstance(checkpoint, dict):
                    # The host archives the path. Cell return values can enter the prompt.
                    return {k: v for k, v in checkpoint.items() if k != "image_ref"}
                return checkpoint
            except Exception as exc:
                return {"capture_error": f"{type(exc).__name__}: {exc}"}

        def plan_snapshot():
            import json
            from pathlib import Path
            try:
                value = json.loads((Path("harness") / "plan.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            return value if isinstance(value, dict) else {}
        '''
    ),
    "harness/plan.py": textwrap.dedent(
        '''\
        from __future__ import annotations

        import json
        from pathlib import Path
        from .events import emit
        from .status import find_milestone, milestone_status, number_milestones

        _PATH = Path("harness") / "plan.json"

        class Plan:
            def __init__(self, path=None):
                self.path = Path(path) if path is not None else _PATH
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self.path.exists():
                    self._write({"goal": "", "milestones": [], "next": None, "next_id": None, "notes": []})

            def _read(self):
                data = number_milestones(json.loads(self.path.read_text(encoding="utf-8")))
                for item in data["milestones"]:
                    item["status"] = milestone_status(item.get("status", "pending"))
                if "next_id" not in data:
                    current = find_milestone(data, data.get("next"))
                    data["next_id"] = current["id"] if current else None
                return data

            def _write(self, data):
                self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\\n",
                                     encoding="utf-8")

            def set_goal(self, goal):
                data = self._read()
                data["goal"] = str(goal)
                self._write(data)
                return {"goal": data["goal"]}

            def add_milestone(self, name, *, target="", evidence="", status="pending", before=None, critical=True):
                data = self._read()
                items = data["milestones"]
                name = str(name)
                status = milestone_status(status)
                if type(critical) is not bool:
                    raise TypeError("critical must be a bool")
                if critical and status == "completed":
                    raise ValueError("Register the outcome first, then submit the observed evidence to verify.check.")
                parent = None
                if before is not None:
                    parent = find_milestone(data, before)
                    if parent is None:
                        raise KeyError(f"unknown milestone: {before!r}")
                    for existing in items:
                        if existing.get("before_id") == parent["id"] and existing["name"] == name:
                            return {k: existing[k] for k in ("id", "name", "status")}
                item = {"id": 1 + max((m["id"] for m in items), default=0), "name": name,
                        "target": str(target), "evidence": str(evidence), "status": status, "critical": critical}
                if parent is None:
                    items.append(item)
                else:
                    item["before_id"] = parent["id"]
                    items.insert(items.index(parent), item)
                    if status != "completed":
                        parent["status"] = "pending"
                        parent.pop("acceptance", None)
                        item["status"] = "active"
                if item["status"] != "completed" and (parent is not None or data.get("next") is None):
                    data["next"], data["next_id"] = name, item["id"]
                self._write(data)
                return {k: item[k] for k in ("id", "name", "status")}

            def revise(self, milestone, *, reason, name=None, target=None, evidence=None):
                data = self._read()
                item = find_milestone(data, milestone)
                if item is None:
                    raise KeyError(f"unknown milestone: {milestone!r}")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("describe the observation that changed the plan")
                changes = {k: str(v) for k, v in dict(name=name, target=target, evidence=evidence).items()
                           if v is not None and str(v) != item.get(k)}
                if changes:
                    previous = {k: item.get(k) for k in changes}
                    data.setdefault("notes", []).append({"milestone_id": item["id"], "reason": reason.strip(),
                                                         "previous": previous, "changes": changes})
                    item.update(changes)
                    if "target" in changes or "evidence" in changes:
                        item.pop("acceptance", None)
                    if item["status"] == "completed" and ("target" in changes or "evidence" in changes):
                        item["status"] = "active"
                        if data["next_id"] is None:
                            data["next_id"] = item["id"]
                    if data["next_id"] == item["id"]:
                        data["next"] = item["name"]
                    self._write(data)
                return {"id": item["id"], "status": item["status"], "changes": changes}

            def mark(self, name, status, *, note=""):
                data = self._update(name, status, note=note, capture=True)
                item = find_milestone(data, name)
                change = {"id": item["id"], "status": item["status"], "next_id": data["next_id"]}
                if "acceptance" in item:
                    change["acceptance"] = item["acceptance"]
                if "checkpoint" in data:
                    change["checkpoint"] = data["checkpoint"]
                return change

            def _update(self, name, status, *, note="", capture=False, claim="", panels=None):
                data = self._read()
                issue = status if status in ("failed", "blocked") else None
                status = milestone_status(status)
                item = find_milestone(data, name)
                if item is None:
                    raise KeyError(f"unknown milestone: {name!r}")
                if status == "completed" and item.get("critical", True):
                    previous = item.get("acceptance") or {}
                    if item["status"] != "completed" or previous.get("verdict") != "approved":
                        decision = emit("milestone.accept", {"milestone": dict(item), "goal": data.get("goal", ""),
                                                            "claim": str(claim or note), "panels": panels})
                        if not isinstance(decision, dict) or decision.get("verdict") not in (
                            "approved", "insufficient_evidence", "not_met"
                        ):
                            decision = {"verdict": "insufficient_evidence", "reason": "Astra review unavailable; retry verification."}
                        item["acceptance"] = decision
                        if decision["verdict"] != "approved":
                            status = "active"
                elif status != "completed":
                    item.pop("acceptance", None)
                item["status"] = status
                if note:
                    item["last_note"] = str(note)
                if status == "completed" and data.get("next_id") == item["id"]:
                    unfinished = [m for m in data["milestones"] if m["status"] != "completed"]
                    following = next((m for m in unfinished if m["id"] == item.get("before_id")), None)
                    if following is not None:
                        while True:
                            prerequisite = next((m for m in unfinished if m.get("before_id") == following["id"]), None)
                            if prerequisite is None:
                                break
                            following = prerequisite
                        following["status"] = "active"
                    else:
                        following = next(iter(unfinished), None)
                    data["next"] = following["name"] if following else None
                    data["next_id"] = following["id"] if following else None
                elif status == "active" and data.get("next_id") is None:
                    data["next"], data["next_id"] = item["name"], item["id"]
                self._write(data)
                if capture and (status == "completed" or issue):
                    checkpoint = emit("plan.mark", {
                        "plan": data, "milestone": dict(item), "goal": data.get("goal", ""),
                        "name": item["name"], "status": status, "issue": issue,
                        "target": item.get("target", ""), "evidence": item.get("evidence", ""),
                        "note": str(note),
                    })
                    if checkpoint is not None:
                        data["checkpoint"] = checkpoint
                return data

            def set_next(self, name):
                data = self._read()
                item = find_milestone(data, name)
                if item is None and name is not None:
                    raise KeyError(f"unknown milestone: {name!r}")
                if item and item["status"] == "pending":
                    item["status"] = "active"
                data["next"] = item["name"] if item else None
                data["next_id"] = item["id"] if item else None
                self._write(data)
                return {"next": data["next"], "next_id": data["next_id"],
                        "status": item["status"] if item else None}

            def show(self):
                return self._read()
        '''
    ),
    "harness/verify.py": textwrap.dedent(
        '''\
        from __future__ import annotations

        import json
        from pathlib import Path
        from .events import emit, plan_snapshot
        from .plan import Plan
        from .status import find_milestone

        _PATH = Path("harness") / "verify.jsonl"

        class Verify:
            def __init__(self, path=None):
                self.path = Path(path) if path is not None else _PATH
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self.path.exists():
                    self.path.write_text("", encoding="utf-8")

            # Both methods still accept the old observation keyword for saved scripts.
            # Evidence is the only verification text returned to the model.
            def check(self, milestone, *, ok, evidence, panels=None, observation=""):
                if not isinstance(ok, bool):
                    raise TypeError("ok must be a verified bool")
                record = {"milestone": milestone, "ok": ok,
                          "plan_status": "completed" if ok else "active",
                          "evidence": str(evidence)}
                return self._append(record, capture=True, panels=panels)

            def check_result(self, milestone, result, *, observation=""):
                def value(key, default=None):
                    if isinstance(result, dict):
                        return result.get(key, default)
                    return getattr(result, key, default)

                # A preview never moved the robot. Even a refused preview must
                # leave the active milestone, evidence images and grasp review alone.
                feasible = value("feasible")
                if value("preview", feasible is not None and value("steps_used") is None):
                    return self._append({
                        "milestone": milestone, "kind": "preview", "status": "preview",
                        "feasible": feasible, "reason": value("reason"), "ok": None,
                        "action_ok": None,
                    }, capture=False)
                status = value("status")
                if (value("blocked") or value("truncated") or feasible is False or value("reached") is False
                        or value("error") or value("ik_error") or value("success") is False):
                    status = "failed"
                elif status is None:
                    status = "passed" if value("reached") is True else "needs_verification"
                # Reaching a pose or closing the fingers cannot verify a grasp,
                # including a grip on one side of a paired move.
                def grip(item):
                    return "holding" in item if isinstance(item, dict) else hasattr(item, "holding")

                if status == "passed" and any(grip(x) for x in (result, value("left"), value("right"))):
                    status = "needs_verification"
                if status not in {"passed", "failed", "needs_verification"}:
                    raise ValueError(f"invalid primitive result status: {status!r}")
                details = {k: value(k) for k in (
                    "reached", "blocked", "truncated", "steps_used", "holding", "opening",
                    "reason", "ik_error", "error"
                ) if value(k) is not None}
                ok = None if status == "needs_verification" else status == "passed"
                record = {
                    "milestone": milestone, "kind": "primitive_result",
                    "primitive": str(value("primitive", type(result).__name__)), "status": status,
                    "ok": ok,
                    "action_ok": value("action_ok", ok),
                    "plan_status": "active",
                    "evidence": str(value("evidence") or (details if details else status)),
                    "error": value("error"),
                }
                return self._append(record, capture=status == "failed")

            def _append(self, record, *, capture, panels=None):
                plan = plan_snapshot()
                ref = record["milestone"]
                item = find_milestone(plan, ref)
                if item is not None:
                    record["milestone_id"] = item["id"]
                    record["milestone"] = item["name"]
                    if record.get("kind") == "preview" or (
                        record.get("kind") == "primitive_result" and item["status"] == "completed"
                    ):
                        # A later primitive can fail while this outcome still holds.
                        record["plan_status"] = item["status"]
                        capture = False
                    else:
                        plan = Plan()._update(item["id"], record["plan_status"], claim=record["evidence"], panels=panels)
                        item = find_milestone(plan, item["id"])
                        record["plan_status"] = item["status"]
                        if record["ok"] is True and "acceptance" in item:
                            decision = record["acceptance"] = item["acceptance"]
                            record["ok"] = {"approved": True, "not_met": False,
                                            "insufficient_evidence": None}[decision["verdict"]]
                elif isinstance(ref, int) or plan.get("milestones") or record.get("plan_status") == "completed":
                    raise KeyError(
                        f"Unknown milestone {ref!r}. Read plan.show()['milestones'] and "
                        "repeat only the check with its integer id. "
                        "Do not repeat the motion to fix this reference."
                    )
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\\n")
                if capture:
                    checkpoint = emit("verify.check", {"record": dict(record),
                                                         "plan": plan})
                    if checkpoint is not None:
                        record["checkpoint"] = checkpoint
                return record

            def recent(self, n=5):
                lines = [line for line in self.path.read_text(encoding="utf-8").splitlines()
                          if line.strip()]
                return [json.loads(line) for line in lines[-max(0, int(n)):]]
        '''
    ),
}


def seed_workspace(workspace: Path) -> list[str]:
    """Write a fresh harness package into an episode workspace."""
    written = []
    for relative, source in HARNESS_FILES.items():
        path = Path(workspace) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        written.append(relative)
    return written


MILESTONE_EXAMPLE = """\
## Milestone format

Register the initial outcomes in dependency order. Keep their IDs when revising the plan. Example
in progress for two placements and a requested final pose

```json
[
  {"id":1,"name":"A placed","target":"A on its support","evidence":"A stays after release","status":"completed"},
  {"id":2,"name":"B placed","target":"B at its destination","evidence":"B stays after release","status":"active"},
  {"id":3,"name":"final pose","target":"requested arm pose","evidence":"measured pose matches","status":"pending"}
]
```

Report only changed milestones, e.g.

```json
[
  {"id": 1, "status": "completed"},
  {"id": 2, "status": "active"}
]
```

"""


def build_harness_prompt(base_prompt: str) -> str:
    contract = (
        "# Structured milestone harness\n\n"
        "After inspecting the scene and any demo, register the requested outcomes before motion. "
        "Run `import harness; plan = harness.Plan(); verify = harness.Verify()` once.\n\n"
        "```text\n"
        "plan.set_goal(goal)\n"
        'plan.add_milestone(name, *, target="", evidence="", status="pending", before=None, critical=True)\n'
        "plan.revise(milestone, *, reason, name=None, target=None, evidence=None)\n"
        "plan.set_next(name)\n"
        'plan.mark(name, status, *, note="")\n'
        "plan.show()\n"
        "verify.check_result(milestone, result)\n"
        "verify.check(milestone, *, ok, evidence, panels=None)\n"
        "verify.recent(n=5)\n"
        "```\n\n"
        "When observations invalidate a milestone, revise its target or evidence by ID. "
        "Preserve the task's required outcomes. If a new physical prerequisite must hold first, "
        "add it with before=original_id, verify it, then resume. A new motion alone uses the same ID.\n\n"
        "Use critical milestones for requested outcomes; critical=False is for supporting steps. "
        "Log routine motions with check_result. To complete a critical outcome, call "
        "verify.check(id, ok=True, evidence=...) with the observed result and any measurement method. "
        "Astra checks the current views independently. For close-ups or before/after evidence, pass panels "
        "as in robo.inspect_views. Only approval completes it. If evidence is insufficient, collect the "
        "requested view or remeasure and resubmit. If the outcome slips, record ok=False to reopen it.\n\n"
    )
    return contract + MILESTONE_EXAMPLE + base_prompt
