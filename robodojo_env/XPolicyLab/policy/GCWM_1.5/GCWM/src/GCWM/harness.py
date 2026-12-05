"""Episode-local plan and evidence helpers exposed to model-written code."""

from __future__ import annotations

import textwrap
from pathlib import Path


HARNESS_FILES = {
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
                return _sink(kind, payload)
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

        _PATH = Path("harness") / "plan.json"

        class Plan:
            def __init__(self, path=None):
                self.path = Path(path) if path is not None else _PATH
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self.path.exists():
                    self._write({"goal": "", "milestones": [], "next": None, "notes": []})

            def _read(self):
                return json.loads(self.path.read_text(encoding="utf-8"))

            def _write(self, data):
                self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\\n",
                                     encoding="utf-8")

            def set_goal(self, goal):
                data = self._read()
                data["goal"] = str(goal)
                self._write(data)
                return data

            def add_milestone(self, name, *, target="", evidence="", status="not_started"):
                data = self._read()
                data["milestones"].append({
                    "name": str(name), "target": str(target), "evidence": str(evidence),
                    "status": str(status),
                })
                if data.get("next") is None:
                    data["next"] = str(name)
                self._write(data)
                return data

            def mark(self, name, status, *, note=""):
                data = self._read()
                for item in data["milestones"]:
                    if item["name"] == name:
                        item["status"] = str(status)
                        if note:
                            item["last_note"] = str(note)
                        break
                else:
                    raise KeyError(f"unknown milestone: {name!r}")
                self._write(data)
                if str(status).lower() in {"confirmed", "failed", "blocked"}:
                    checkpoint = emit("plan.mark", {
                        "plan": data, "milestone": dict(item), "goal": data.get("goal", ""),
                        "name": str(name), "status": str(status),
                        "target": item.get("target", ""), "evidence": item.get("evidence", ""),
                        "note": str(note),
                    })
                    if checkpoint is not None:
                        data["checkpoint"] = checkpoint
                return data

            def set_next(self, name):
                data = self._read()
                data["next"] = name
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
                record = {"milestone": str(milestone), "ok": ok,
                          "evidence": str(evidence), "observation": str(observation)}
                return self._append(record, capture=True)

            def check_result(self, milestone, result, *, observation=""):
                status = getattr(result, "status", None)
                if status is None and isinstance(result, dict):
                    status = result.get("status")
                if status is None:
                    if bool(getattr(result, "blocked", False)) or bool(
                        getattr(result, "truncated", False)
                    ):
                        status = "failed"
                    elif hasattr(result, "reached") and not bool(result.reached):
                        status = "needs_verification"
                    else:
                        status = "passed"
                if status not in {"passed", "failed", "needs_verification"}:
                    raise ValueError(f"invalid primitive result status: {status!r}")
                value = lambda key, default=None: (
                    result.get(key, default) if isinstance(result, dict)
                    else getattr(result, key, default)
                )
                record = {
                    "milestone": str(milestone), "kind": "primitive_result",
                    "primitive": str(value("primitive", type(result).__name__)), "status": status,
                    "ok": None if status == "needs_verification" else status == "passed",
                    "action_ok": value("action_ok", status == "passed"),
                    "plan_status": "failed" if status == "failed" else "in_progress",
                    "evidence": str(value("evidence", repr(result))),
                    "observation": str(observation or value("observation", "")),
                    "error": value("error"),
                }
                return self._append(record, capture=status == "failed")

            def _append(self, record, *, capture):
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\\n")
                if capture:
                    checkpoint = emit("verify.check", {"record": dict(record),
                                                         "plan": plan_snapshot()})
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


def build_harness_prompt(base_prompt: str) -> str:
    contract = (
        "# Structured milestone harness\n\n"
        "Before motion, run `import harness`, `plan = harness.Plan()` and "
        "`verify = harness.Verify()` once. Record the complete ordered plan. "
        "Use these signatures directly. Pass arguments after * by keyword.\n\n"
        "```text\n"
        "plan.set_goal(goal)\n"
        'plan.add_milestone(name, *, target="", evidence="", status="not_started")\n'
        "plan.set_next(name)\n"
        'plan.mark(name, status, *, note="")\n'
        "plan.show()\n"
        'verify.check_result(milestone, result, *, observation="")\n'
        'verify.check(milestone, *, ok, evidence, observation="")\n'
        "verify.recent(n=5)\n"
        "```\n\n"
        "Call `plan.set_next(name)` before working on a registered milestone. "
        "Pass the returned primitive result to `verify.check_result` for progress. "
        "After inspecting evidence, pass a Python bool as `ok` to `verify.check`. "
        "`verify.check`, a failed `verify.check_result`, and "
        "`plan.mark` with `confirmed`, `failed`, or `blocked` capture the current head-camera "
        "image; `in_progress` marks do not. The OpenAI runtime keeps the latest head-camera "
        "checkpoint per completed milestone as historical imagery. New image batches replace "
        "ordinary previews and requested originals. Older filenames can remain in text after "
        "their images are removed. Use robo.show only for a camera and frame you have seen. "
        "Context images are capped by `max_context_images` (default 40). "
        "archived images remain on disk. Command success alone is not physical success.\n\n"
    )
    return contract + base_prompt
