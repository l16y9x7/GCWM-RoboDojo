"""Capture policy-declared milestone evidence at the current native step."""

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
    """Host callback used by the workspace harness; it never executes robot actions."""

    def __init__(self, robo: Any, workspace: Path, out_dir: Path) -> None:
        self.robo = robo
        self.workspace = Path(workspace).resolve()
        self.archive = Path(out_dir).resolve() / "milestones"
        self.archive.mkdir(parents=True, exist_ok=True)
        self._sequence = 0
        self._pending: list[tuple[str, bytes, str, dict[str, Any]]] = []
        self._lock = threading.Lock()

    def _plan(self) -> dict[str, Any]:
        try:
            data = json.loads((self.workspace / "harness/plan.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def context(self) -> dict[str, Any]:
        plan = self._plan()
        next_name = plan.get("next")
        return {
            "milestone_hint": next_name if isinstance(next_name, str) and next_name else None,
            "goal": str(plan.get("goal") or ""),
        }

    def _milestone(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        plan = payload.get("plan") or self._plan()
        if not isinstance(plan, dict):
            plan = {}
        record = payload.get("record") if kind == "verify.check" else None
        name = str((record or {}).get("milestone") or payload.get("name") or "")
        if not name:
            raise ValueError("a milestone checkpoint requires a milestone name")
        item = payload.get("milestone")
        if not isinstance(item, dict):
            item = next(
                (entry for entry in plan.get("milestones", [])
                 if isinstance(entry, dict) and entry.get("name") == name),
                {},
            )
        if record is not None:
            verification = {
                key: record.get(key) for key in ("ok", "evidence", "observation")
            }
            status = "confirmed" if verification["ok"] else "failed"
        else:
            verification = None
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
                "source": {"camera": "cam_head", "native_step": None,
                           "image_sha256": None, "image_ref": None},
            }
            png: bytes | None = None
            try:
                state = self.robo.state()
                step = int(state.step)
                checkpoint["source"]["native_step"] = step
                capture = getattr(getattr(self.robo, "_backend", None), "_capture", None)
                data = (capture.artifact_path("cam_head.png", step).read_bytes() if capture is not None
                        else self.robo.artifact("cam_head.png", step=step))
                if not isinstance(data, (bytes, bytearray)):
                    raise TypeError("head-camera artifact must be PNG bytes")
                png = bytes(data)
                image_name = f"{checkpoint_id}_cam_head.png"
                image_path = self.archive / image_name
                image_path.write_bytes(png)
                from PIL import Image

                with Image.open(io.BytesIO(png)) as image:
                    image_sha256 = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                checkpoint["source"].update({
                    "image_sha256": image_sha256,
                    "png_sha256": hashlib.sha256(png).hexdigest(),
                    "image_ref": str(image_path),
                })
            except Exception as exc:  # noqa: BLE001 - evidence failure is recorded
                checkpoint["capture_error"] = f"{type(exc).__name__}: {exc}"
            serialized = json.dumps(checkpoint, ensure_ascii=False)
            for path in (self.archive / "checks.jsonl", self.workspace / "harness/checkpoints.jsonl"):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(serialized + "\n")
            (self.archive / f"{checkpoint_id}.json").write_text(
                json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if png is not None:
                self._pending.append((
                    f"{checkpoint_id}_cam_head.png", png, "cam_head", deepcopy(checkpoint)
                ))
            return {
                "checkpoint_id": checkpoint_id,
                "milestone": milestone["name"],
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
