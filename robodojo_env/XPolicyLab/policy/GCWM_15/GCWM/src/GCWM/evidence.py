"""Capture policy-declared milestone evidence at the current native step."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import views
from .milestone_status import (
    find_milestone,
    lite_goal_id,
    milestone_status,
    milestone_summary,
    reopen_milestones,
    review_reason,
)
from .robodojo import HOME_TOL_RAD

_FULL_OPEN = 1.0 - .03  # Same feedback tolerance as the controller's completed OPEN.


def _criteria(item):
    criteria = (item.get("target", ""), item.get("evidence", ""))
    return criteria + (json.dumps(item["refs"]),) if "refs" in item else criteria


class MilestoneRecorder:
    """Host callback used by the workspace harness; it never executes robot actions."""

    def __init__(self, robo: Any, workspace: Path, out_dir: Path) -> None:
        self.robo = robo
        self.workspace = Path(workspace).resolve()
        self.archive = Path(out_dir).resolve() / "milestones"
        self.archive.mkdir(parents=True, exist_ok=True)
        self._sequence = 0
        self._pending: list[tuple[str, bytes, str, dict[str, Any]]] = []
        self._lock = threading.Lock()
        self.review_completion: Callable[[dict], dict] | None = None
        self.review_notice: Callable[[dict], None] | None = None
        self._approved: dict[int, tuple[str, ...]] = {}
        self._maintain: dict[int, tuple[str, ...]] = {}
        self._initial = None

    def _violations(self, fields, state) -> list[str]:
        issues = []
        for field in fields:
            side, requirement = field.split("_")
            arm = state.arm(side)
            if requirement == "open":
                if not arm.gripper >= _FULL_OPEN:
                    issues.append(f"{side} opening {arm.gripper:.3f}, expected fully open")
            else:
                if self._initial is None:
                    self._initial = state if state.step == 0 else self.robo.state(step=0)
                start = self._initial.arm(side).joints
                if not start or len(start) != len(arm.joints) or not all(
                    abs(a - b) <= HOME_TOL_RAD for a, b in zip(start, arm.joints, strict=True)
                ):
                    issues.append(f"{side} arm not verified at initial joints")
        return issues

    def _check_maintained(self) -> None:
        """Check both measured endpoints, including KEEP travel during another action."""
        if not self._maintain:
            return
        state = self.robo._latest_state()
        plan = None
        notices = []
        for mid, fields in self._maintain.items():
            issues = self._violations(fields, state)
            if not issues:
                continue
            if plan is None:
                plan = self._plan()
            item = find_milestone(plan, mid)
            if not item or item["status"] != "completed":
                continue
            detail = {"reason": ", ".join(issues), "step": int(state.step)}
            reopen_milestones(plan, [item], detail, select=False)
            notices.append({"milestone_id": mid, "status": "reopened",
                            "plan_status": item["status"], **detail})
        if notices:
            memory = getattr(getattr(self.robo, "_ledger", None), "memory", None)
            if memory is not None:
                memory.sync_plan(plan)
            (self.workspace / "harness/plan.json").write_text(
                json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            for notice in notices:
                mid = notice["milestone_id"]
                self._approved.pop(mid, None)
                self._maintain.pop(mid, None)
                if self.review_notice is not None:
                    self.review_notice(notice)

    def pending_acceptance(self) -> list:
        """Check successes against decisions received by this episode's host."""
        self._check_maintained()
        milestones = self._plan().get("milestones", [])
        pending = []
        if not any(m.get("critical", True) for m in milestones):
            pending.append("register the required task outcomes")
        for m in milestones:
            if m.get("recheck") or (m.get("critical", True) and (
                m.get("status") != "completed" or (m.get("acceptance") or {}).get("verdict") != "approved"
                or self._approved.get(m.get("id")) != _criteria(m)
            )):
                pending.append(m.get("id"))
        return pending

    def _plan(self) -> dict[str, Any]:
        try:
            data = json.loads((self.workspace / "harness/plan.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def context(self) -> dict[str, Any]:
        plan = self._plan()
        next_name = plan.get("next")
        active = find_milestone(plan, plan.get("next_id") or next_name) or {}
        milestones = [milestone_summary(m) for m in plan.get("milestones", [])]
        if getattr(self.robo, "_lite_mode", False):
            statuses = {m["id"]: m["status"] for m in milestones}
            mid = lite_goal_id(active.get("id"), statuses)
            if mid != active.get("id"):
                active = find_milestone(plan, mid) if mid is not None else {}
            next_name = active.get("name")
        return {
            "milestone_hint": next_name if isinstance(next_name, str) and next_name else None,
            "milestone_id": active.get("id"),
            "milestone_target": active.get("target"),
            "milestone_evidence": active.get("evidence"),
            "goal": str(plan.get("goal") or ""),
            "milestones": milestones,
        }

    def bind_action(self, tool: str, args: dict, milestones: dict[str, int] | None,
                    *, resolved: dict | None = None) -> Callable | None:
        """Freeze the plan at dispatch, even if the cell selects another ID later."""
        plan = self.context()
        available = {m["id"]: m["status"] for m in plan["milestones"] if m["status"] != "completed"}
        current = plan["milestone_id"]
        paired = tool == "move_both"
        arms = [a for a in ("left", "right") if not args[a].get("hold")] if paired else [args.get("arm")]
        if paired and milestones is not None and getattr(self.robo, "_lite_mode", False):
            supplied = milestones if isinstance(milestones, dict) else {}
            owners = {a: mid for a in arms
                      if type(mid := supplied.get(a)) is int and mid in available}
            if resolved is not None:
                resolved.update(owners)
            if not owners:
                return (lambda record, result: self._check_maintained()) if self._maintain else None
        elif milestones is not None:
            if not paired or not isinstance(milestones, dict) or set(milestones) != set(arms):
                raise ValueError("Supply one milestone ID per moving arm in milestones.")
            if any(type(mid) is not int or mid not in available for mid in milestones.values()):
                raise ValueError("Use unfinished integer IDs from plan.show(compact=True).")
            owners = {a: milestones[a] for a in arms}
        else:
            if current not in available or not arms:
                if not self._maintain:
                    return None
                return lambda record, result: self._check_maintained()
            if (len(arms) == 2 and not getattr(self.robo, "_lite_mode", False)
                    and any(mid != current and s == "active" for mid, s in available.items())):
                raise ValueError("Multiple active milestones. Pass milestones=dict(left=left_id, right=right_id). "
                                 "Use the same ID for a shared outcome.")
            owners = dict.fromkeys(arms, current)
        if len(owners) == 2 and owners["left"] == owners["right"]:
            owners = {"both": owners["left"]}

        # This is the episode-local package installed by play._use_workspace.
        from harness import Verify

        def record_result(record, result):
            self._check_maintained()
            verify = Verify(_action=(tool, record.summary.get("step"), record.index))
            if tool == "insert":
                # The raw insertion stroke precedes the public insert() wrapper.
                # Reaching the TCP target never establishes that the part is seated.
                result = dict(result, primitive=tool, preview=False, status="needs_verification",
                              truncated=bool(result.get("truncated") or self.robo._truncated))
            checks = record.summary["milestone_checks"] = []
            for arm, mid in owners.items():
                outcome = verify.check_result(mid, result, arm=arm)
                checks.append({"id": mid, "arm": arm, "status": outcome["status"]})

        return record_result

    def _milestone(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        plan = payload.get("plan") or self._plan()
        if not isinstance(plan, dict):
            plan = {}
        record = payload.get("record") if kind == "verify.check" else None
        name = str((record or {}).get("milestone") or payload.get("name") or "")
        if not name:
            raise ValueError("a milestone checkpoint requires a milestone name")
        provided = payload.get("milestone")
        provided = provided if isinstance(provided, dict) else {}
        ref = (record or {}).get("milestone_id") or provided.get("id") or name
        item = {**(find_milestone(plan, ref) or {}), **provided}
        if record is not None:
            verification = {key: record[key] for key in ("ok", "evidence", "arm", "acceptance") if key in record}
            status = "completed" if verification["ok"] else "active"
            issue = "failed" if verification["ok"] is False else None
        else:
            verification = None
            raw = payload.get("status") or item.get("status") or "pending"
            status = milestone_status(raw)
            issue = review_reason({"status": raw, "issue": payload.get("issue")})
            if status == "completed" and item.get("acceptance"):
                verification = {"ok": True, "evidence": payload.get("note", ""), "acceptance": item["acceptance"]}
        decision = (verification or {}).get("acceptance")
        independent = decision and decision.get("source") != "policy_self_check"
        mid = item.get("id") or (record or {}).get("milestone_id")
        completion = None
        if status == "completed" and getattr(self.robo, "_lite_mode", False):
            completion = self.robo._ledger.memory._goals.get(mid, {}).get("completion")
        return {
            "id": mid,
            **({"completion": deepcopy(completion)} if completion else {}),
            **({"refs": item["refs"]} if item.get("refs") else {}),
            "name": name,
            "goal": str(plan.get("goal") or payload.get("goal") or ""),
            "target": str(item.get("target") or payload.get("target") or ""),
            "evidence": str((verification or {}).get("evidence")
                            or payload.get("evidence") or item.get("evidence") or ""),
            "status": status,
            "issue": issue,
            "note": str(payload.get("note") or item.get("last_note") or ""),
            "verification": verification,
            "source": "independent_verification" if independent else "policy_self_check",
        }

    def __call__(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        if kind == "milestone.already_completed":
            if self.review_notice is not None:
                self.review_notice(payload)
            return {}
        if kind == "plan.recheck":
            for mid in payload["ids"]:
                self._approved.pop(mid, None)
                self._maintain.pop(mid, None)
            return {"step": int(self.robo.state().step)}
        if kind == "milestone.accept":
            if self.review_completion is None:
                return {"verdict": "insufficient_evidence", "reason": "Review unavailable; retry verification."}
            decision = self.review_completion(payload)
            item = payload["milestone"]
            notices = {k: decision[k] for k in ("spacing_warning", "outline_advice") if decision.get(k)}
            if (decision.get("source") == "policy_self_check" and notices and self.review_notice is not None):
                # Surface uncertainty even when the actor does not print the return value.
                self.review_notice({"milestone_id": item["id"], **notices})
            self._maintain.pop(item["id"], None)
            if decision.get("verdict") == "approved" and decision.get("maintain"):
                fields = tuple(decision["maintain"])
                issues = self._violations(fields, self.robo._latest_state())
                if issues:
                    # Keep the same decision in the review report and the plan.
                    decision.update(verdict="not_met", reason=", ".join(issues),
                                    next_check="Restore and verify the requested hand state.")
                    decision.pop("maintain")
                else:
                    self._maintain[item["id"]] = fields
            if decision.get("verdict") == "approved":
                self._approved[item["id"]] = _criteria(item)
            else:
                self._approved.pop(item["id"], None)
            return decision
        if kind not in {"verify.check", "plan.mark"}:
            raise ValueError(f"unknown milestone event: {kind!r}")
        with self._lock:
            milestone = self._milestone(kind, payload)
            self._sequence += 1
            checkpoint_id = f"checkpoint_{self._sequence:04d}"
            checkpoint: dict[str, Any] = {
                "checkpoint_id": checkpoint_id,
                "event_sequence": self._sequence,
                "event_kind": kind,
                "recorded_at": time.time(),
                "milestone": milestone,
                "source": {"camera": "overview", "cameras": [], "native_step": None,
                           "image_sha256": None, "image_ref": None},
            }
            # Keep plan progress in the archive for retention decisions, outside the caption.
            plan = payload.get("plan") or self._plan()
            stages = plan.get("milestones") if isinstance(plan, dict) else None
            if stages:
                checkpoint["plan_total"] = len(stages)
                checkpoint["plan_remaining"] = sum(
                    milestone_status(stage.get("status", "pending")) != "completed"
                    for stage in stages
                )
            preview: bytes | None = None
            capture_error = None
            try:
                state = self.robo.state()
                step = int(state.step)
                checkpoint["source"]["native_step"] = step
                images = views.snapshot(self.robo, step)
                if not images:
                    raise ValueError(f"no camera images at step {step}")
                data = views.overview(images, step=step)
                image_name = f"{checkpoint_id}_overview.jpg"
                image_path = self.archive / image_name
                image_path.write_bytes(data)
                from PIL import Image

                with Image.open(io.BytesIO(data)) as image:
                    image_sha256 = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                checkpoint["source"].update({
                    "image_sha256": image_sha256,
                    "cameras": list(images),
                    "frame_sha256": views.frame_digest(images),
                    "jpeg_sha256": hashlib.sha256(data).hexdigest(),
                    "image_ref": str(image_path),
                })
                preview = data
            except Exception as exc:  # noqa: BLE001 - evidence failure is recorded
                checkpoint["capture_error"] = f"{type(exc).__name__}: {exc}"
                capture_error = f"{type(exc).__name__} while capturing the milestone image"
            if issue := review_reason(milestone):
                reason = milestone["note"] or milestone["evidence"] or issue
                lite = getattr(self.robo, "_lite_mode", False)
                if not lite:
                    self.robo._ledger.pause_motion(kind, reason, checkpoint["source"]["native_step"])
                else:
                    # A new verification can follow an older plan note. Preserve the
                    # current observation as an actor report, never as a physical fact.
                    observation = milestone["evidence"] if kind == "verify.check" else reason
                    memory = self.robo._ledger.memory
                    memory.deferred_goals.report(memory, milestone["id"], observation or issue)
                    verification = milestone.get("verification") or {}
                    if kind == "verify.check" and verification.get("ok") is False:
                        memory.retry.report(memory, milestone["id"], verification.get("arm"))
                if lite and kind == "plan.mark":
                    self.robo._ledger.memory.reported_issue(milestone["id"])
                elif (kind == "verify.check" and not capture_error and milestone["evidence"]
                      and (milestone.get("verification") or {}).get("ok") is False
                      and not milestone["verification"].get("acceptance")
                      and (review := getattr(self.robo, "_review_failed_grasp", None))):
                    review(milestone, step)
            public_source = {k: v for k, v in checkpoint["source"].items() if k != "image_ref"}
            public_source["image_id"] = image_name if preview is not None else None
            public = dict(checkpoint, source=public_source)
            if capture_error:
                public["capture_error"] = capture_error
            for path, record in ((self.archive / "checks.jsonl", checkpoint),
                                 (self.workspace / "harness/checkpoints.jsonl", public)):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            (self.archive / f"{checkpoint_id}.json").write_text(
                json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if preview is not None:
                self._pending.append((
                    image_name, preview, "overview", deepcopy(public)
                ))
            return {
                "checkpoint_id": checkpoint_id,
                "milestone": milestone["name"],
                "milestone_id": milestone["id"],
                "status": milestone["status"],
                "native_step": checkpoint["source"]["native_step"],
                "image_id": public_source["image_id"],
                **({"capture_error": capture_error} if capture_error else {}),
            }

    def drain(self) -> list[tuple[str, bytes, str, dict[str, Any]]]:
        with self._lock:
            pending, self._pending = self._pending, []
            return pending
