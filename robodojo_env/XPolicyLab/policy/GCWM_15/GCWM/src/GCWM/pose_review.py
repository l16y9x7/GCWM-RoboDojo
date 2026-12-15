"""Bind a disturbed object's face check to a view in the current verifier overview."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .views import CAMERAS

# Appended only to affected, explicitly face-sensitive verification requests.
FACE_PROMPT = (
    " Recheck the affected face after the recorded disturbance. For approval include "
    'face_check={"view":<one ID from face_review.live_views>,"feature":<visible surface '
    "relief, interior or readable marking unique to that side>}. Use the current overview. "
    "An outline, in-plane direction or gap cannot distinguish the two faces. If uncertain, "
    "return insufficient_evidence and name a view that would reveal the difference."
)

_FACE = re.compile(
    r"\b(?:face|side|front|back|opening|label|pattern|marking|surface|print|logo|opens)"
    r"(?:\s+(?:is|faces?|facing|points?|pointing))*[\s-]+(?:up|down)(?:wards?)?\b"
    # A named part may express which surface is uppermost in a resting pose.
    r"|\b(?:flat|level|lying|laid|resting)(?:\s*,\s*|\s+with\s+)(?:the\s+)?"
    r"[a-z-]+[\s-]+(?:up|down)(?:wards?)?\b(?=\s*(?:[,.;]|and\b|$))"
    r"|(?:正面|反面|背面|面|开口|标签|标记|图案|字样)(?:朝|向)(?:上|下)",
    re.I,
)
# Require a positive cue about a surface. A complete planar pose (even with
# asymmetric ends) still does not identify the exposed face. Actual pixel
# interpretation remains the responsibility of the existing visual verifier.
_RELIEF = re.compile(
    r"\b(?:concav\w*|convex\w*|recess\w*|indent\w*|emboss\w*|inset|raised|bevel\w*|"
    r"interior|cavity|hollow|grooves?|ridges?|curv\w*\s+(?:up|down|in|out)\w*)\b"
    r"|凹|凸|内壁|内侧|浮雕|倒角|沟槽",
    re.I,
)
_MARK = re.compile(
    r"\b(?:logo|label|print\w*|lettering|text|pattern|markings?|engraving|design)\b"
    r"|标识|标签|文字|字样|印刷|图案|标记",
    re.I,
)
_OBSERVED = re.compile(
    r"\b(?:visible|seen|readable|legible|shows?|exposed|reads?)\b|看见|看到|可见|可读|清晰",
    re.I,
)
_UNRESOLVED = re.compile(
    r"\b(?:cannot|can['’]t|unsure|uncertain|unknown|unclear|ambiguous|unverified|"
    r"possibly|maybe|hidden|indistinguishable|(?:may|might|could)\s+be|no(?!\s+obstruction)|"
    r"not\s+(?:clearly\s+)?(?:visible|readable|discernible|sure))\b"
    r"|无法|不能|不确定|不清|看不|不可见|未确认|可能|难以",
    re.I,
)


@dataclass(frozen=True)
class PoseReview:
    step: int
    risk: dict
    views: dict[str, str]

    def context(self):
        return {"disturbance": self.risk, "live_views": list(self.views)}

    def validate(self, check, *, reason=""):
        if not isinstance(check, dict):
            return None
        view, feature = check.get("view"), check.get("feature")
        if not isinstance(view, str) or view not in self.views:
            return None
        if not isinstance(feature, str) or _UNRESOLVED.search(feature):
            return None
        feature = feature.strip()[:240]
        if not (_RELIEF.search(feature) or (_MARK.search(feature) and _OBSERVED.search(feature))):
            return None
        # An approval can contradict its supporting feature. Restrict this check to
        # the relevant clause so uncertainty about a different measurement is allowed.
        if any(
            _UNRESOLVED.search(clause)
            and re.search(r"\b(?:face|side|orientation)\b|朝向|正反", clause, re.I)
            for clause in re.split(r"[.,;。；，]", reason)
        ):
            return None
        return {
            "step": self.step,
            "camera": self.views[view],
            "feature": feature,
            "event_id": self.risk["event_id"],
        }


def pose_review(item, risk, step, cameras):
    """Scope to this outcome only. Incidental requirements in the full task do not apply."""
    if not risk or risk["step"] > step:
        return None
    if not any(_FACE.search(item.get(k) or "") for k in ("target", "evidence")):
        return None
    views = {f"{camera}@{step}": camera for camera in CAMERAS if cameras.get(camera) is not None}
    return PoseReview(step, risk, views)
