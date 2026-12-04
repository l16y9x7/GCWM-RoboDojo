"""Capture milestone evidence at the instant the policy records its self-check."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any


class MilestoneRecorder:
    """Episode-local host callback; captures never execute another robot action."""

    def __init__(self, robo: Any, workspace: Path, out_dir: Path) -> None:
        self.robo = robo
        self.workspace = Path(workspace).resolve()
        self.archive = Path(out_dir).resolve() / "milestones"
        self.archive.mkdir(parents=True, exist_ok=True)
        self._sequence = 0
        self._pending: list[tuple[str, bytes, str, dict[str, Any]]] = []
        self._verifications: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _plan(self) -> dict[str, Any]:
        try:
            data = json.loads((self.workspace / "harness/plan.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def context(self) -> dict[str, Any]:
        """Context attached to actual SAM calls, before a later milestone capture."""
        plan = self._plan()
        hint = plan.get("next")
        return {
            "milestone_hint": hint if isinstance(hint, str) and hint else None,
            "goal": str(plan.get("goal") or ""),
        }

    def _verification(self, name: str) -> dict[str, Any] | None:
        return deepcopy(self._verifications.get(name))

    def _milestone(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        plan = payload.get("plan") or self._plan()
        if not isinstance(plan, dict):
            plan = {}
        verification = payload.get("record") if kind == "verify.check" else None
        name = str((verification or {}).get("milestone") or payload.get("name") or "")
        if not name:
            raise ValueError("a milestone checkpoint requires a milestone name")
        item = payload.get("milestone")
        if not isinstance(item, dict):
            item = next((item for item in plan.get("milestones", [])
                         if isinstance(item, dict) and item.get("name") == name), {})
        if verification is not None:
            verification = {key: verification.get(key) for key in ("ok", "evidence", "observation")}
            status = "confirmed" if verification["ok"] else "failed"
        else:
            verification = self._verification(name)
            status = str(payload.get("status") or item.get("status") or "").lower()
        return {
            "name": name,
            "goal": str(plan.get("goal") or payload.get("goal") or ""),
            "target": str(item.get("target") or payload.get("target") or ""),
            "evidence": str((verification or {}).get("evidence")
                            or payload.get("evidence") or item.get("evidence") or ""),
            "status": status,
            "note": str(payload.get("note") or item.get("last_note") or ""),
            "verification": verification,
            "source": "policy_self_check",
        }

    def _perception(self, checkpoint: dict[str, Any]) -> None:
        getter = getattr(getattr(self.robo, "_backend", None), "perception_records", None)
        try:
            records = list(getter()) if callable(getter) else []
            # Backend records are JSON artifacts; copy now so later calls cannot mutate evidence.
            records = json.loads(json.dumps(records, ensure_ascii=False))
        except Exception as exc:
            checkpoint["sam3_status"] = "unavailable"
            checkpoint["sam3_error"] = f"{type(exc).__name__}: {exc}"
            return
        source = checkpoint["source"]
        name = checkpoint["milestone"]["name"]
        related = []
        for record in records:
            if not isinstance(record, dict):
                continue
            same_step = (
                source.get("native_step") is not None
                and record.get("native_step") == source["native_step"]
            )
            same_camera = record.get("camera") == source["camera"]
            same_image = (
                source.get("image_sha256") is not None
                and record.get("image_sha256") == source["image_sha256"]
            )
            if same_step and same_camera and same_image:
                relation = "same_image"
            elif (same_step and record.get("camera") in {"cam_left_wrist", "cam_right_wrist"}
                  and not same_camera):
                relation = "same_native_step_other_camera"
            elif record.get("milestone_hint") == name:
                relation = "earlier_evidence"
            else:
                continue
            related.append({**record, "relation": relation})
        checkpoint["sam3_detections"] = related
        checkpoint["sam3_status"] = (
            "recorded" if related else "no_matching_evidence" if records else "not_run"
        )

    def _write(self, checkpoint: dict[str, Any]) -> None:
        serialized = json.dumps(checkpoint, ensure_ascii=False)
        for path in (
            self.archive / "checks.jsonl",
            self.workspace / "harness/checkpoints.jsonl",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(serialized + "\n")
        (self.archive / f"{checkpoint['checkpoint_id']}.json").write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )

    def __call__(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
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
                "source": {"camera": "cam_head", "native_step": None, "image_sha256": None},
                "sam3_detections": [],
                "sam3_status": "not_run",
            }
            png = None
            image_name = f"{checkpoint_id}_cam_head.png"
            try:
                # Read the step once and request that exact immutable native artifact.
                # Using step=-1 later would mislabel multiple checkpoints in one cell.
                state = self.robo.state()
                step = int(state.step)
                checkpoint["source"]["native_step"] = step
                data = self.robo.artifact("cam_head.png", step=step)
                if not isinstance(data, (bytes, bytearray)):
                    raise TypeError("head-camera artifact must be PNG bytes")
                from PIL import Image

                from .runtime.hosts.perception_evidence import image_fingerprint

                with Image.open(io.BytesIO(data)) as image:
                    fingerprint = image_fingerprint(image.convert("RGB"))
                png = bytes(data)
                image_path = self.archive / image_name
                image_path.write_bytes(png)
                checkpoint["source"].update({
                    "image_sha256": fingerprint,
                    "png_sha256": hashlib.sha256(png).hexdigest(),
                    "image_ref": str(image_path),
                })
            except Exception as exc:
                png = None
                checkpoint["capture_error"] = f"{type(exc).__name__}: {exc}"
            self._perception(checkpoint)
            self._write(checkpoint)
            if kind == "verify.check":
                self._verifications[milestone["name"]] = {
                    **milestone["verification"],
                    "checkpoint_id": checkpoint_id,
                    "native_step": checkpoint["source"]["native_step"],
                }
            if png is not None:
                self._pending.append((image_name, png, "cam_head", deepcopy(checkpoint)))
            summary = {
                "checkpoint_id": checkpoint_id,
                "milestone": milestone["name"],
                "status": milestone["status"],
                "native_step": checkpoint["source"]["native_step"],
                "image_ref": checkpoint["source"].get("image_ref"),
                "sam3_status": checkpoint["sam3_status"],
                "sam3_count": len(checkpoint["sam3_detections"]),
            }
            if checkpoint.get("capture_error"):
                summary["capture_error"] = checkpoint["capture_error"]
            return summary

    def drain(self) -> list[tuple[str, bytes, str, dict[str, Any]]]:
        with self._lock:
            pending, self._pending = self._pending, []
            return pending
