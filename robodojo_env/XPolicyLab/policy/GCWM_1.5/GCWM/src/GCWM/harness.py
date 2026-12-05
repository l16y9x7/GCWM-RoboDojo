"""Episode-local plan and evidence helpers exposed to model-written code."""

from __future__ import annotations

import textwrap
from pathlib import Path


HARNESS_FILES = {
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
                return data

            def add_milestone(self, name, *, target="", evidence="", status="pending"):
                data = self._read()
                number = 1 + max((m["id"] for m in data["milestones"]), default=0)
                data["milestones"].append({
                    "id": number, "name": str(name), "target": str(target), "evidence": str(evidence),
                    "status": milestone_status(status),
                })
                if data.get("next") is None and data["milestones"][-1]["status"] != "completed":
                    data["next"] = str(name)
                    data["next_id"] = number
                self._write(data)
                return data

            def mark(self, name, status, *, note=""):
                return self._update(name, status, note=note, capture=True)

            def _update(self, name, status, *, note="", capture=False):
                data = self._read()
                issue = status if status in ("failed", "blocked") else None
                status = milestone_status(status)
                item = find_milestone(data, name)
                if item is None:
                    raise KeyError(f"unknown milestone: {name!r}")
                item["status"] = status
                if note:
                    item["last_note"] = str(note)
                if status == "completed" and data.get("next_id") == item["id"]:
                    following = next(
                        (m for m in data["milestones"] if m["status"] != "completed"), None
                    )
                    data["next"] = following["name"] if following else None
                    data["next_id"] = following["id"] if following else None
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
                return data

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

            def check(self, milestone, *, ok, evidence, observation=""):
                if not isinstance(ok, bool):
                    raise TypeError("ok must be a verified bool")
                record = {"milestone": milestone, "ok": ok,
                          "plan_status": "completed" if ok else "active",
                          "evidence": str(evidence), "observation": str(observation)}
                return self._append(record, capture=True)

            def check_result(self, milestone, result, *, observation=""):
                def value(key, default=None):
                    if isinstance(result, dict):
                        return result.get(key, default)
                    return getattr(result, key, default)

                status = value("status")
                if status is None:
                    if value("blocked") or value("truncated"):
                        status = "failed"
                    elif not value("reached", True):
                        status = "needs_verification"
                    else:
                        status = "passed"
                if status not in {"passed", "failed", "needs_verification"}:
                    raise ValueError(f"invalid primitive result status: {status!r}")
                record = {
                    "milestone": milestone, "kind": "primitive_result",
                    "primitive": str(value("primitive", type(result).__name__)), "status": status,
                    "ok": None if status == "needs_verification" else status == "passed",
                    "action_ok": value("action_ok", status == "passed"),
                    "plan_status": "active",
                    "evidence": str(value("evidence", repr(result))),
                    "observation": str(observation or value("observation", "")),
                    "error": value("error"),
                }
                return self._append(record, capture=status == "failed")

            def _append(self, record, *, capture):
                plan = plan_snapshot()
                ref = record["milestone"]
                item = find_milestone(plan, ref)
                if item is not None:
                    record["milestone_id"] = item["id"]
                    record["milestone"] = item["name"]
                    plan = Plan()._update(item["id"], record["plan_status"])
                elif isinstance(ref, int) or plan.get("milestones"):
                    raise KeyError(
                        f"Unknown milestone {ref!r}. Read plan.show()['milestones'] and "
                        "repeat only the check with its integer id. Keep action labels in "
                        "observation. Do not repeat the motion to fix this reference."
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

Use a list of dictionaries, one per milestone. The harness assigns integer IDs
starting at 1 in registration order. Keep each ID for the whole episode, even
when retrying. A milestone ID is independent of the action step and sim frame.

Example of a plan partway through execution. Choose the actual milestones,
their count and their evidence from this episode.

```json
[
  {"id": 1, "name": "survey", "target": "Identify the relevant region", "evidence": "The region is visible and distinguishable", "status": "completed"},
  {"id": 2, "name": "align", "target": "Reach the intended alignment", "evidence": "The wrist view confirms alignment", "status": "active"},
  {"id": 3, "name": "verify", "target": "Check the requested end state", "evidence": "The final observation meets the task criteria", "status": "pending"}
]
```

Register each item once with `plan.add_milestone(name, target=..., evidence=...)`.
Read the assigned IDs with `plan.show()["milestones"]`. Use the integer ID in
`plan.set_next(2)`, `plan.mark(2, ...)`, `verify.check_result(2, result)` and
`verify.check(2, ok=..., evidence=...)`. A unique registered name also works.
Keep action labels in `observation`. Reuse the milestone ID for each action
toward the same target, for example `verify.check_result(2, move, observation="approach")`.

In later summaries keep one short dictionary per milestone. Give actual observations
separately from the planned evidence. Do not repeat unchanged targets.

```json
[
  {"id": 1, "status": "completed", "observation": "Region visible in the opening view"},
  {"id": 2, "status": "active", "observation": "Alignment remains unclear in the wrist view"},
  {"id": 3, "status": "pending", "observation": ""}
]
```

"""


def build_harness_prompt(base_prompt: str) -> str:
    contract = (
        "# Structured milestone harness\n\n"
        "Before motion, run `import harness`, `plan = harness.Plan()` and "
        "`verify = harness.Verify()` once. Record the complete ordered plan. "
        "Use these signatures directly. Pass arguments after * by keyword.\n\n"
        "```text\n"
        "plan.set_goal(goal)\n"
        'plan.add_milestone(name, *, target="", evidence="", status="pending")\n'
        "plan.set_next(name)\n"
        'plan.mark(name, status, *, note="")\n'
        "plan.show()\n"
        'verify.check_result(milestone, result, *, observation="")\n'
        'verify.check(milestone, *, ok, evidence, observation="")\n'
        "verify.recent(n=5)\n"
        "```\n\n"
        "Use only `pending`, `active` and `completed` for milestones. "
        "New milestones start pending. Call `plan.set_next(name)` to activate one. "
        "`verify.check_result` records primitive progress and keeps the milestone active. "
        "After inspecting evidence, call `verify.check` with a Python bool. "
        "True marks the milestone completed. False keeps it active for correction. "
        "No separate mark is needed after a check. Record obstacles in evidence or notes. "
        "`verify.check`, a failed `verify.check_result`, and "
        "`plan.mark(name, 'completed')` capture the current three-view "
        "overview. Each caption describes the image immediately below it. Milestone images "
        "show the scene at the labeled step and reflect your own assessment. Check the "
        "step before treating one as current. Matching action and milestone views share one image. "
        "History keeps the latest checkpoint per milestone. New image batches replace "
        "ordinary previews and requested originals. Use robo.show only for a camera and "
        "frame you have seen. Context images are capped by `max_context_images` (default 40). "
        "Command success alone is not physical success.\n\n"
    )
    return contract + MILESTONE_EXAMPLE + base_prompt
