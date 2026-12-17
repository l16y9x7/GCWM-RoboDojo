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

        _sink = _scene = None

        def bind(callback, *, scene=None):
            global _sink, _scene
            _sink, _scene = callback, scene

        def primary(path, default):
            return path == default or path.resolve() == default.resolve()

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
                return {"capture_error": f"{type(exc).__name__} while recording milestone evidence"}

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
        from . import events
        from .status import find_milestone, milestone_status, milestone_summary, number_milestones, reopen_milestones

        _PATH = Path("harness") / "plan.json"

        def _registration(item, compact):
            if compact:
                return milestone_summary(item)
            return {key: item[key] for key in ("id", "name", "status", "refs") if key in item}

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
                if events._scene is not None and events.primary(self.path, _PATH):
                    events._scene.sync_plan(data)

            def _refs(self, refs):
                scene = events._scene
                if scene is not None and (events.primary(self.path, _PATH) or refs is not None):
                    return scene.resolve_refs(refs)
                if refs is not None:
                    raise ValueError("Milestone refs require a bound scene.")

            def _emit(self, kind, payload):
                if events._scene is None or events.primary(self.path, _PATH):
                    return events.emit(kind, payload)

            def set_goal(self, goal):
                data = self._read()
                data["goal"] = str(goal)
                self._write(data)
                return {"goal": data["goal"]}

            def add_milestone(self, name=None, *, target="", evidence="", status="pending", before=None,
                              critical=True, refs=None):
                # Historical cells supply a label. New plans use the target as the internal label.
                compact = name is None
                if compact and (not isinstance(target, str) or not target.strip()):
                    raise ValueError("Supply an observable target.")
                data = self._read()
                items = data["milestones"]
                name = target if compact else str(name)
                status = milestone_status(status)
                if type(critical) is not bool:
                    raise TypeError("critical must be a bool")
                if critical and status == "completed":
                    raise ValueError("Register the outcome first, then submit the observed evidence to verify.check.")
                refs = self._refs(refs)
                parent = None
                if before is not None:
                    parent = find_milestone(data, before)
                    if parent is None:
                        raise KeyError(f"unknown milestone: {before!r}")
                    for existing in items:
                        if existing.get("before_id") == parent["id"] and existing["name"] == name:
                            if refs != existing.get("refs"):
                                raise ValueError(f"Prerequisite {existing['id']} has different refs. Use plan.revise.")
                            return _registration(existing, compact)
                item = {"id": 1 + max((m["id"] for m in items), default=0), "name": name,
                        "target": str(target), "evidence": str(evidence), "status": status, "critical": critical}
                if refs is not None:
                    item["refs"] = refs
                if compact:
                    item["_label_from_target"] = True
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
                return _registration(item, compact)

            def revise(self, milestone, *, reason, name=None, target=None, evidence=None, refs=None):
                data = self._read()
                item = find_milestone(data, milestone)
                if item is None:
                    raise KeyError(f"unknown milestone: {milestone!r}")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("describe the observation that changed the plan")
                changes = {k: str(v) for k, v in dict(name=name, target=target, evidence=evidence).items()
                           if v is not None and str(v) != item.get(k)}
                if refs is not None:
                    resolved = self._refs(refs)
                    if resolved != item.get("refs"):
                        changes["refs"] = resolved
                if changes:
                    if "name" in changes:
                        item.pop("_label_from_target", None)
                    if "target" in changes and item.get("_label_from_target"):
                        if not changes["target"].strip():
                            raise ValueError("Supply an observable target.")
                        item["name"] = changes["target"]
                    previous = {k: item.get(k) for k in changes}
                    data.setdefault("notes", []).append({"milestone_id": item["id"], "reason": reason.strip(),
                                                         "previous": previous, "changes": changes})
                    item.update(changes)
                    if changes.keys() & {"target", "evidence", "refs"}:
                        item.pop("acceptance", None)
                        if item["status"] == "completed":
                            item["status"] = "active"
                            data["next_id"] = item["id"]
                    if data["next_id"] == item["id"]:
                        data["next"] = item["name"]
                    self._write(data)
                return {"id": item["id"], "status": item["status"], "changes": changes}

            def recheck(self, ids, *, reason):
                data = self._read()
                ids = [ids] if type(ids) is int else ids
                if not isinstance(ids, (list, tuple)) or not ids or any(type(mid) is not int for mid in ids):
                    raise ValueError("Supply the IDs of the affected outcomes.")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("Describe what may have disturbed those outcomes.")
                affected = []
                for mid in dict.fromkeys(ids):
                    item = find_milestone(data, mid)
                    if item is None:
                        raise KeyError(f"unknown milestone: {mid!r}")
                    if item["status"] == "completed" or item.get("recheck"):
                        affected.append(item)
                reopened = [item["id"] for item in affected]
                if reopened:
                    notice = self._emit("plan.recheck", {"ids": reopened}) or {}
                    detail = {"reason": reason.strip()}
                    if "step" in notice:
                        detail["step"] = notice["step"]
                    reopen_milestones(data, affected, detail)
                    self._write(data)
                return {"reopened": reopened, "next_id": data["next_id"]}

            def mark(self, name, status, *, note=""):
                data = self._update(name, status, note=note, capture=True)
                item = find_milestone(data, name)
                change = {"id": item["id"], "status": item["status"], "next_id": data["next_id"]}
                if "acceptance" in item:
                    change["acceptance"] = item["acceptance"]
                if "checkpoint" in data:
                    change["checkpoint"] = data["checkpoint"]
                return change

            def _update(self, name, status, *, note="", capture=False, claim="", panels=None, checks=None):
                data = self._read()
                issue = status if status in ("failed", "blocked") else None
                status = milestone_status(status)
                item = find_milestone(data, name)
                if item is None:
                    raise KeyError(f"unknown milestone: {name!r}")
                if status == "completed" and item.get("recheck") and not str(claim).strip():
                    raise ValueError("Use verify.check with fresh evidence after the disturbance.")
                previous = item.get("acceptance") or {}
                if status == "completed" and (
                    item.get("critical", True) or checks is not None or previous.get("checks")
                ):
                    if item.get("recheck") or item["status"] != "completed" or previous.get("verdict") != "approved":
                        decision = self._emit("milestone.accept", {
                            "milestone": dict(item), "goal": data.get("goal", ""),
                            "claim": str(claim or note), "panels": panels,
                            **({"checks": checks} if checks is not None else {}),
                        })
                        if not isinstance(decision, dict) or decision.get("verdict") not in (
                            "approved", "insufficient_evidence", "not_met"
                        ):
                            decision = {"verdict": "insufficient_evidence", "reason": "Review unavailable; retry verification."}
                        item["acceptance"] = decision
                        if decision["verdict"] != "approved":
                            status = "active"
                elif status != "completed":
                    item.pop("acceptance", None)
                if status == "completed":
                    item.pop("recheck", None)
                reopened = item["status"] == "completed" and status == "active"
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
                elif reopened or (status == "active" and data.get("next_id") is None):
                    data["next"], data["next_id"] = item["name"], item["id"]
                self._write(data)
                if capture and (status == "completed" or issue):
                    checkpoint = self._emit("plan.mark", {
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
                if item and item["status"] == "completed":
                    raise ValueError("This milestone is completed. Use plan.recheck before correcting it.")
                if item and item["status"] == "pending":
                    item["status"] = "active"
                data["next"] = item["name"] if item else None
                data["next_id"] = item["id"] if item else None
                self._write(data)
                return {"next": data["next"], "next_id": data["next_id"],
                        "status": item["status"] if item else None}

            def show(self, *, compact=False):
                data = self._read()
                return [milestone_summary(m) for m in data["milestones"]] if compact else data
        '''
    ),
    "harness/verify.py": textwrap.dedent(
        '''\
        from __future__ import annotations

        import json
        from collections import deque
        from pathlib import Path
        from . import events
        from .events import emit, plan_snapshot
        from .plan import Plan
        from .status import find_milestone

        _PATH = Path("harness") / "verify.jsonl"
        # Old cells can still explicitly check a just-returned result. Match by
        # object identity so two identical moves always remain separate actions.
        _automatic = deque(maxlen=16)

        class Verify:
            def __init__(self, path=None, *, _action=None):
                self.path = Path(path) if path is not None else _PATH
                self._action = _action
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self.path.exists():
                    self.path.write_text("", encoding="utf-8")

            # Both methods still accept the old observation keyword for saved scripts.
            # Evidence is the only verification text returned to the model.
            def check(self, milestone, *, ok, evidence, panels=None, observation="", checks=None):
                """Submit object evidence. Only accepted=True confirms a new completion.

                On refusal read acceptance.reason and acceptance.next_check. ok=False reports loss.
                A duplicate check leaves the completed plan alone without a new verdict.
                Lite: checks=[dict(measurement_id=g["measurement_id"], min_m=lo, max_m=hi)]
                reads current approach_gap evidence. max_m alone bounds magnitude.
                Default field="gap_m" is axial. Use "lateral_offset_m" for transverse error.
                """
                if not isinstance(ok, bool):
                    raise TypeError("ok must be a verified bool")
                if ok and checks is not None and events._scene is not None and not events._scene.lite_mode:
                    raise ValueError("Optional numeric checks are available in Lite.")
                record = {"milestone": milestone, "ok": ok, "accepted": False,
                          "plan_status": "completed" if ok else "active",
                          "evidence": str(evidence)}
                return self._append(record, capture=True, panels=panels, checks=checks)

            def check_result(self, milestone, result, *, arm=None, observation=""):
                """Check an action's return values locally and record its outcome without approving the milestone."""
                primary = events.primary(self.path, _PATH)
                if self._action is None and primary:
                    for previous, row in reversed(_automatic):
                        if previous is result and milestone in (row["milestone_id"], row["milestone"]) and (
                            arm is None or arm == row.get("arm")
                        ):
                            return dict(row)
                row = self._check_result(milestone, result, arm)
                if self._action is not None and primary and "milestone_id" in row:
                    _automatic.append((result, dict(row)))
                return row

            def _check_result(self, milestone, result, arm):
                def value(key, default=None):
                    if isinstance(result, dict):
                        return result.get(key, default)
                    return getattr(result, key, default)

                if arm not in (None, "left", "right", "both"):
                    raise ValueError("arm must be left, right or both")
                # A preview never moved the robot. Even a refused preview must
                # leave the active milestone, evidence images and grasp review alone.
                feasible = value("feasible")
                if value("preview", feasible is not None and value("steps_used") is None):
                    return self._append({
                        "milestone": milestone, "kind": "preview", "status": "preview",
                        "feasible": feasible, "reason": value("reason"), "ok": None,
                        **{key: value(key) for key in ("predicted_reached", "approximate")
                           if value(key) is not None},
                        "action_ok": None,
                    }, capture=False)
                missing = object()
                sides = {name: value(name, missing) for name in ("left", "right")}
                paired = all(side is not missing for side in sides.values())
                if paired:
                    if arm is None:
                        acting = [name for name, side in sides.items() if side is not None]
                        if len(acting) != 1:
                            return {"milestone": milestone, "status": "needs_arm", "ok": None,
                                    "action_ok": None, "evidence": "Reuse this result with arm='left' or "
                                    "'right' for independent milestones, or 'both' for a shared outcome."}
                        arm = acting[0]
                    if arm != "both":
                        result = sides[arm]
                reported_arm = value("arm")
                if reported_arm and arm not in (None, reported_arm):
                    raise ValueError(f"The result is for {reported_arm}, not {arm}. Reuse the matching result.")
                arm = arm or reported_arm
                if result is None:
                    return self._append({
                        "milestone": milestone, "kind": "primitive_result", "status": "not_executed",
                        "arm": arm, "ok": None, "action_ok": None, "evidence": "No motion result for this arm.",
                    }, capture=False)
                status = value("status")
                # Both arm records carry the same episode-end flag. Use the actual
                # side outcome when attributing a paired action to one hand.
                ended = value("truncated") and (not paired or arm == "both")
                if (value("blocked") or ended or value("feasible") is False or value("reached") is False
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
                    "dist_to_target_m", "estimated_depth", "lateral_error", "reason", "ik_error", "error"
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
                if arm:
                    record["arm"] = arm
                return self._append(record, capture=status == "failed")

            def _append(self, record, *, capture, panels=None, checks=None):
                if self._action is not None:
                    record["action"], record["step"], record["call_index"] = self._action
                # A scratch log cannot attest to, or update, an episode milestone.
                if events._scene is not None and not events.primary(self.path, _PATH):
                    record.pop("plan_status", None)
                    self._log(record)
                    return record
                plan = plan_snapshot()
                ref = record["milestone"]
                item = find_milestone(plan, ref)
                if item is not None:
                    record["milestone_id"] = item["id"]
                    record["milestone"] = item["name"]
                    if record.get("plan_status") == "completed" and item["status"] == "completed":
                        # Never attach an old approval to a new claim or a new image.
                        notice = {"milestone_id": item["id"], "status": "already_completed",
                                  "plan_status": "completed", "ok": None, "accepted": False,
                                  "reason": "No new review. Call plan.recheck first to reassess this outcome."}
                        previous = item.get("acceptance") or {}
                        if previous.get("step") is not None:
                            notice["previous_approval_step"] = previous["step"]
                        emit("milestone.already_completed", dict(notice))
                        return notice
                    if record.get("plan_status") is None or (
                        record.get("kind") == "primitive_result" and item["status"] == "completed"
                    ):
                        # A preview, an inactive arm, or a later primitive cannot undo a verified outcome.
                        record["plan_status"] = item["status"]
                        capture = False
                    elif record.get("kind") == "primitive_result" and item["status"] == "active":
                        # No plan transition for intermediate movements.
                        record["plan_status"] = "active"
                    else:
                        plan = Plan()._update(item["id"], record["plan_status"], claim=record["evidence"],
                                              panels=panels, checks=checks)
                        item = find_milestone(plan, item["id"])
                        record["plan_status"] = item["status"]
                        if record["ok"] is True and "acceptance" in item:
                            decision = record["acceptance"] = item["acceptance"]
                            record["ok"] = {"approved": True, "not_met": False,
                                            "insufficient_evidence": None}[decision["verdict"]]
                            # Lite can accept the actor's own decision and still flag
                            # an inconclusive second opinion in the same Python call.
                            review = decision.get("independent_review") or {}
                            if review.get("advisory"):
                                record.update(advisory=True, reason=review["reason"], next_check=review["next_check"])
                            elif review.get("verdict") == "not_met":
                                record.update(reason=decision["reason"], next_check=decision["next_check"])
                            if (record["ok"] is not True and decision.get("reason")
                                    and decision.get("source") == "policy_self_check"):
                                record["reason"] = decision["reason"]
                        if "accepted" in record:
                            record["accepted"] = record["ok"] is True and item["status"] == "completed"
                elif isinstance(ref, int) or plan.get("milestones") or record.get("plan_status") == "completed":
                    raise KeyError(
                        f"Unknown milestone {ref!r}. Read plan.show(compact=True) and "
                        "repeat only the check with its integer id. "
                        "Do not repeat the motion to fix this reference."
                    )
                self._log(record)
                if capture:
                    checkpoint = emit("verify.check", {"record": dict(record),
                                                         "plan": plan})
                    if checkpoint is not None:
                        record["checkpoint"] = checkpoint
                return record

            def _log(self, record):
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\\n")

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


ROLE = """\
You control a dual-arm robot. Follow the task card and its constraints.

# Workflow

Run this once at the start of your first Python call, even for a demo lookup.
Reuse `plan` and `verify` for the rest of the episode.

```python
import harness
plan, verify = harness.Plan(), harness.Verify()
```

1. Inspect the scene and any demo. Register objects and plan milestones before moving.
2. Choose a skill, act and check results. Pause when you need a new view.
3. Revise as needed. Finish when all outcomes are approved and still hold."""

PLANNING_GUIDE = """\
# Demonstrations

Study coordination, support and release. Measure poses in the live scene.

## Demo API

- Reuse any attached grid. Otherwise `robo.demo()` gets the grid and gripper events
  on demand. Skip if unavailable.
- Examples start at 1, frames at 0. Use `robo.demo(frames=selected_frames)`
  or inclusive start/end/count (default 6, max 8).

## Scene objects

Register visible objects once with `ids = robo.objects(labels)`. Reuse IDs across
changes. Add only new objects. Bind aliases with `robo.objects(aliases={label: obj})`.
Use `f'{obj}/part'` for separate protection boxes.

Before acting or replanning, call `robo.observe` only for relevant changes.
Give the current camera as evidence. Use stable one-word tags for orientation
and relation=(predicate, other_id). Visibility is visible/partial/hidden.
Set changed=True for a visible shift or rotation, uncertain=True if unclear.
`robo.memory(obj)` shows facts and recent operations.

# Milestones

A milestone is an observable outcome.

## Goal and milestones

Call `plan.set_goal(goal)`. Break the goal into milestones. Combine only independent
outcomes proven together. Link each goal to objects or desired relations with
`refs=[obj]` or `refs=[(obj, relation, other)]`. Arms use `'@left'`, `'@right'`.

- `id` stays fixed.
- `target` states the desired result.
- `evidence` describes how to verify it.
- Keep each distance and units in its own outcome. Check for shifts after release
  and withdrawal. Measure bounded gaps between actual edges with `approach_gap`
  at the current step for review.
- `status` is `pending`, `active` or `completed`.

Report the initial list once, then only changed milestones by ID and status.

## Verify outcomes

The reviewer sees the current overview. For changes show before and after.
For order, counts or crossings show the sequence. Attach 1–6 previously shown views
with `panels`, e.g. `panels=[dict(camera='cam_head', step=s)]`.

## Update the plan

Changing target, evidence criteria or refs reopens the outcome for review.

## Milestone API

- `plan.set_goal(goal)` records the goal.
- `mid = plan.add_milestone(target=target, evidence=evidence, refs=refs)["id"]`
  Add `before=existing_id` for a prerequisite.
- `plan.show(compact=True)` lists milestones and refs.
- `plan.set_next(mid)` selects an unfinished milestone for subsequent actions.
- `verify.check(mid, ok=True, evidence=claim, panels=panels)`
  Describe observations in `claim`. Panels are optional. `ok=True` requests review,
  `ok=False` reports failure or loss. Check `result["plan_status"] == "completed"`.
  `result["ok"]` can be None. Branch on `result["accepted"]` for a fresh success.
  If refused, read the reason in `acceptance` before continuing. An already completed
  target requires no new work unless disturbed.
- `verify.recent(n=5)` returns recent checks.
- `plan.recheck(ids, reason=reason)` selects the first reopened ID.
- `plan.revise(mid, reason=reason, target=target, evidence=evidence, refs=refs)`
  Give a reason and only changed fields."""


def build_harness_prompt(base_prompt: str, *, definitions: str = "") -> str:
    return "\n\n".join(part for part in (ROLE, definitions, PLANNING_GUIDE, base_prompt) if part)
