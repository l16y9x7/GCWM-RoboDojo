"""Per-episode visual action receipts, each tied to recorded primitive frames."""
from __future__ import annotations

from copy import deepcopy
import json
from math import inf
import os
from pathlib import Path

from .button_verification import verify_press_frames
from .object_verification import verify_key, verify_kong


PHASES = {
    "press": ("before", "pressed", "released"),
    "key": ("aligned", "inserted", "turned"),
    "kong": ("before", "after_retract", "after_draw"),
}
CRITERIA = {
    "press": {
        "initial": "Identify the requested cap and its fixed base, initially at rest.",
        "down": "The same cap visibly bottoms out relative to that base; wrist travel alone is insufficient.",
        "rebound": "The same cap visibly returns to its initial height after release.",
    },
    "key": {
        "aligned": "Key tip visibly lines up with the keyhole.",
        "inserted": "Insertion depth is visible from shaft exposure or a seating shoulder at the lock face.",
        "turned": "The key itself visibly rotates about the lock axis, approximately 60 degrees clockwise as viewed from the insertion side.",
        "retained": "The rotated key remains seated at the same depth in the final view.",
    },
    "kong": {
        "identity": "Identify the matching triplet in the before view and track the same tiles.",
        "triplet": "All three matching tiles are face-up after the arm retracts and remain so after drawing.",
        "neighbors": "All other previously standing neighboring tiles are visible and remain upright.",
        "source": "The replacement tile is drawn from the correct end of the wall.",
        "position": "The replacement tile is flush at the required end of the player's row.",
        "orientation": "Its final face and orientation agree with the standing row.",
    },
}


def unknown(reason):
    return {"status": "unknown", "reason": reason}


def read_review(text, criteria):
    try:
        if isinstance(text, str) and text.strip().startswith("```"):
            lines = text.strip().splitlines()
            if lines[0] in ("```", "```json") and lines[-1] == "```":
                text = "\n".join(lines[1:-1])
        checks = json.loads(text)
        if not isinstance(checks, dict) or set(checks) != set(criteria):
            return unknown("incomplete_visual_review")
        for check in checks.values():
            if (not isinstance(check, dict) or check.get("status") not in
                    ("confirmed", "contradicted", "unknown") or
                    not isinstance(check.get("evidence"), str) or not check["evidence"].strip()):
                return unknown("invalid_visual_evidence")
    except (TypeError, ValueError):
        return unknown("unreadable_visual_review")
    states = {item["status"] for item in checks.values()}
    status = ("contradicted" if "contradicted" in states else
              "confirmed" if states == {"confirmed"} else "unknown")
    return {"status": status, "checks": checks}


def _frame_refs(refs):
    if not isinstance(refs, (list, tuple)) or len(refs) != 3:
        raise ValueError("supply three chronological primitive steps or [step, sim_step] pairs")
    out = []
    for value in refs:
        if type(value) is int:
            value = (value, None)
        if (not isinstance(value, (list, tuple)) or len(value) != 2 or
                type(value[0]) is not int or value[0] < 0 or
                (value[1] is not None and (type(value[1]) is not int or value[1] < 1))):
            raise ValueError("use absolute recorded steps; intermediate sim_step starts at 1")
        out.append(tuple(value))
    order = [(step, inf if sub is None else sub) for step, sub in out]
    if not order[0] < order[1] < order[2]:
        raise ValueError("three distinct chronological frame references required")
    return out


def _moment(ref):
    return (ref[0], inf if ref[1] is None else ref[1])


class ActionVerifier:
    def __init__(self):
        self.attempts = {}
        self.pending = []
        self.reviewer = None

    def assess(self, robo, action, attempt_id, target, camera, refs):
        if action not in PHASES or camera not in robo.CAMERAS:
            raise ValueError("unsupported action or camera")
        if not all(isinstance(s, str) and 0 < len(s.strip()) <= 120 for s in (attempt_id, target)):
            raise ValueError("attempt_id and target must be stable, nonempty labels")
        target, attempt_id = target.strip(), attempt_id.strip()
        refs = _frame_refs(refs)
        anchor = refs[1][0]
        for other_id, previous in self.attempts.items():
            same = (action, target, anchor) == (previous["action"], previous["target"], previous["anchor_step"])
            if other_id == attempt_id and not same:
                raise ValueError("this attempt_id already identifies a different action")
            if same and other_id != attempt_id:
                raise ValueError(f"reuse original attempt_id {other_id!r} for this action")
            if (action == "press" and other_id != attempt_id and previous["action"] == action
                    and previous["target"] == target):
                previous_refs = previous["frames"]
                if max(_moment(refs[0]), _moment(previous_refs[0])) < min(
                        _moment(refs[-1]), _moment(previous_refs[-1])):
                    raise ValueError("overlapping press attempts on the same button; check the frame indices")
        old = self.attempts.get(attempt_id)
        if old and old["status"] != "unknown":
            return self._emit(old)
        profiles_path = os.environ.get("ROBODOJO_ACTION_CALIBRATION")
        calibration = None
        config_error = None
        if profiles_path:
            try:
                profiles = json.loads(Path(profiles_path).read_text(encoding="utf-8"))
                calibration = profiles.get(action, {}).get(target, {}).get(camera)
            except (OSError, ValueError, AttributeError) as exc:
                config_error = str(exc)
        method = "calibrated" if calibration is not None or config_error else "visual_review"
        receipt = {"action": action, "attempt_id": attempt_id, "target": target,
                   "anchor_step": anchor, "camera": camera, "frames": refs, "method": method}
        from .._backend import ToolError
        try:
            frames = {}
            for phase, (step, sub) in zip(PHASES[action], refs):
                frames[phase] = (robo.image(camera, step=step) if sub is None else
                                 robo.sim_frames(step, sim_step=sub)[0]["images"][camera])
            if len({im.shape for im in frames.values()}) != 1:
                result = unknown("frame_sizes_differ")
            elif config_error:
                result = unknown(f"invalid_calibration: {config_error}")
            elif calibration is None:
                if (old and all(old.get(k) == v for k, v in receipt.items())
                        and old.get("reason") not in ("visual review unavailable", "one visual review per cell")):
                    return self._emit(old)
                result = (self.reviewer(action, target, frames) if self.reviewer else
                          unknown("visual_reviewer_unavailable"))
            elif action == "press":
                result = verify_press_frames(*frames.values(), **calibration)
            else:
                result = (verify_key if action == "key" else verify_kong)(frames, calibration)
        except (IndexError, KeyError, OSError, ToolError, RuntimeError, TypeError, ValueError) as exc:
            result = unknown(f"evidence_unavailable: {exc}")
        receipt.update(result)
        self.attempts[attempt_id] = receipt
        return self._emit(receipt)

    def _emit(self, receipt):
        current = self._counts(deepcopy(receipt))
        self.pending.append(deepcopy(current))
        return current

    def _counts(self, receipt):
        if receipt["action"] == "press":
            related = [a["status"] for a in self.attempts.values()
                       if a["action"] == "press" and a["target"] == receipt["target"]]
            receipt.update(confirmed_count=related.count("confirmed"), pending_count=related.count("unknown"))
        return receipt
