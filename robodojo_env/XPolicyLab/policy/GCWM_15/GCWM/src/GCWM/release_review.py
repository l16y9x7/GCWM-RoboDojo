"""Read-only release evidence for the independent milestone verifier."""

import re

from .evidence import _FULL_OPEN

_RELEASE = re.compile(
    r"\b(?:releas(?:e|ed|ing)|let go|(?:set|put) down|(?<!in )plac(?:e|ed|ement)|"
    r"withdrawn|grippers? (?:fully )?open|resting (?:separately |independently )?(?:on|in)|"
    r"independently supported|upright on (?:the )?tabletop)\b"
    r"|松爪|松开|释放|放下|放置|撤手|独立支撑", re.I,
)
_INTERMEDIATE = re.compile(
    r"\b(?:before|without|do not|not yet|prior to) (?:the )?(?:releas|plac|open|letting go)"
    r"|\b(?:while|still) (?:held|holding|grasped|gripping)\b|松爪前|释放前|保持夹持|不松爪",
    re.I,
)
_HANDS = (r"(left(?: and right)?|right(?: and left)?|both) "
          r"(?:measured )?(?:grippers?|hands?|jaws?|openings?)")
_FULL = r"(?:(?:fully|completely) open(?:ed)?|open (?:fully|completely|all the way))"
_OPEN_REQUIREMENT = re.compile(
    rf"\b(?:{_HANDS} (?:(?:are|is|remain|stays?) )?{_FULL}|{_FULL} (?:the )?{_HANDS})\b"
    r"|([左右双两])(?:侧|个|只)?(?:手|夹爪|爪)(?:都|均|已)?(?:全开|完全张开)", re.I,
)


def _requirements(item):
    """A before-frame in the evidence must not cancel a requested final release."""
    required = item.get("requires_release")
    hands = set()
    for field in ("target", "evidence"):
        text = (item.get(field) or "").lower()
        clauses = re.split(r"[;；,，。.]|\bthen\b|(?=\bafter (?:the )?release\b)", text)
        final = " ".join(c for c in clauses if not _INTERMEDIATE.search(c))
        for match in _OPEN_REQUIREMENT.finditer(final):
            side = next(part for part in match.groups() if part)
            side = {"左": "left", "右": "right"}.get(side, side)
            hands.update([side] if side in ("left", "right") else ("left", "right"))
        if required is None:
            if hands or _RELEASE.search(final):
                required = True
            elif field == "target" and _INTERMEDIATE.search(text):
                return False, set()
    return required, hands


def _jaw_evidence(records, mid, arm, pending_target):
    """Bind the current stroke to the requested ID, then follow that hand through KEEP."""
    latest = opening = None
    for record in reversed(records):
        s, args = record.summary, record.kwargs
        data = s.get("arms", {}).get(arm, {})
        if opening is None:
            opening = data.get("opening")
        spec = args.get(arm) if record.tool == "move_both" else (
            args if args.get("arm") == arm else None
        )
        if not spec or spec.get("hold"):
            continue
        owners = {c["id"] for c in s.get("milestone_checks", ())
                  if c.get("arm") in (arm, "both")
                  and c.get("status") in ("passed", "needs_verification", "failed")}
        if s.get("recording_error") or s.get("step") is None:
            return None
        if latest is None:
            if owners != {mid}:
                return None
            latest = s["step"]
        if spec.get("gripper") not in (-1, 1):
            continue
        grip = data if record.tool == "move_both" else s
        if opening is None:
            opening = grip.get("opening")
        if opening is None or not 0 <= opening <= 1:
            return None
        result = dict(step=latest, jaw_step=s["step"], opening=opening)
        if grip.get("opening_before") is not None:
            result["opening_before"] = grip["opening_before"]
        if spec["gripper"] == -1:
            if owners != {mid} and pending_target is None:
                return None  # A completed opening ended the previous grasp.
            result["open_target"] = spec.get("opening", 1.)
        elif grip.get("holding") is True:
            result["held_at_closure"] = True
        else:
            return None
        return result
    return None


def release_review(robo, item: dict, step: int) -> dict:
    """Check explicit full opening on live feedback, otherwise inspect the owned grasp.

    A partial opening alone proves neither support nor detachment. Leave those
    decisions to the verifier's fresh image, including after a measured retreat.
    """
    required, full = _requirements(item)
    if not required or type(item.get("id")) is not int:
        return {}
    records = [r for r in robo._ledger.records if r.stateful
               and r.summary.get("steps_used", getattr(r, "env_steps", None)) != 0]
    if records and records[-1].summary.get("step") != step:
        records = []
    state = robo._latest_state() if full else None
    arms, pending = {}, []
    for arm in ("left", "right"):
        if arm in full:
            opening = state.arm(arm).gripper
            arms[arm] = dict(step=step, opening=opening, open_target=1.)
            if not opening >= _FULL_OPEN:
                pending.append(arm)
            continue
        target = getattr(robo, "_pending_open", {}).get(arm)
        evidence = _jaw_evidence(records, item["id"], arm, target)
        if not evidence:
            continue
        arms[arm] = evidence
        if (target is not None and target == evidence.get("open_target")
                and evidence["opening"] < target):
            evidence["opening_pending"] = True
            pending.append(arm)
        elif evidence.get("held_at_closure") and arm in getattr(robo, "_supporting", ()):
            evidence["still_supporting"] = True
            pending.append(arm)
    if not arms:
        return {}
    return dict(step=max(a["step"] for a in arms.values()), arms=arms, pending=pending)
