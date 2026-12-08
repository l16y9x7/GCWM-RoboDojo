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
from .milestone_status import find_milestone, milestone_status, review_reason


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
        self._approved: dict[int, tuple[str, str]] = {}

    def pending_acceptance(self) -> list:
        """Check successes against decisions received by this episode's host."""
        critical = [m for m in self._plan().get("milestones", []) if m.get("critical", True)]
        if not critical:
            return ["register the required task outcomes"]
        return [m.get("id") for m in critical if m.get("status") != "completed"
                or (m.get("acceptance") or {}).get("verdict") != "approved"
                or self._approved.get(m.get("id")) != (m.get("target", ""), m.get("evidence", ""))]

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
        return {
            "milestone_hint": next_name if isinstance(next_name, str) and next_name else None,
            "milestone_id": active.get("id"),
            "milestone_target": active.get("target"),
            "milestone_evidence": active.get("evidence"),
            "goal": str(plan.get("goal") or ""),
            "milestones": [{k: m[k] for k in ("id", "name", "status", "before_id") if k in m}
                           for m in plan.get("milestones", [])],
        }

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
        return {
            "id": item.get("id") or (record or {}).get("milestone_id"),
            "name": name,
            "goal": str(plan.get("goal") or payload.get("goal") or ""),
            "target": str(item.get("target") or payload.get("target") or ""),
            "evidence": str((verification or {}).get("evidence")
                            or payload.get("evidence") or item.get("evidence") or ""),
            "status": status,
            "issue": issue,
            "note": str(payload.get("note") or item.get("last_note") or ""),
            "verification": verification,
            "source": "astra_verification" if (verification or {}).get("acceptance") else "policy_self_check",
        }

    def __call__(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        if kind == "milestone.accept":
            if self.review_completion is None:
                return {"verdict": "insufficient_evidence", "reason": "Astra review unavailable; retry verification."}
            decision = self.review_completion(payload)
            item = payload["milestone"]
            if decision.get("verdict") == "approved":
                self._approved[item["id"]] = item.get("target", ""), item.get("evidence", "")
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
            if issue := review_reason(milestone):
                reason = milestone["note"] or milestone["evidence"] or issue
                self.robo._ledger.pause_motion(kind, reason, checkpoint["source"]["native_step"])
            serialized = json.dumps(checkpoint, ensure_ascii=False)
            for path in (self.archive / "checks.jsonl", self.workspace / "harness/checkpoints.jsonl"):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(serialized + "\n")
            (self.archive / f"{checkpoint_id}.json").write_text(
                json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if preview is not None:
                self._pending.append((
                    image_name, preview, "overview", deepcopy(checkpoint)
                ))
            return {
                "checkpoint_id": checkpoint_id,
                "milestone": milestone["name"],
                "milestone_id": milestone["id"],
                "status": milestone["status"],
                "native_step": checkpoint["source"]["native_step"],
                "image_ref": checkpoint["source"].get("image_ref"),
                **({"capture_error": checkpoint["capture_error"]}
                   if "capture_error" in checkpoint else {}),
            }

    def drain(self) -> list[tuple[str, bytes, str, dict[str, Any]]]:
        with self._lock:
            pending, self._pending = self._pending, []
            return pending
