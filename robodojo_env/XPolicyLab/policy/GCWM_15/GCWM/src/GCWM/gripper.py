"""X5 parallel jaws. Keep target geometry separate from closure feedback."""

import math

# Each finger travels 0..44 mm. The normalized controller also commands
# 10 mm of overtravel on closure. A pad gap is twice the single joint travel.
MAX_GAP_MM = 88.0
OVERTRAVEL_MM = 20.0
STROKE_MM = MAX_GAP_MM + OVERTRAVEL_MM
OFFICIAL_CLOSED_OFFSET_MM = 2.3
OFFICIAL_CLOSED_SCALE_MM = 109.1


def _checked_gap(gap_mm, field):
    try:
        gap = float(gap_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number in (0, 88]") from exc
    if isinstance(gap_mm, bool) or not 0 < gap <= MAX_GAP_MM:
        raise ValueError(f"{field} must be in (0, 88]. Use CLOSE to squeeze.")
    return gap


def opening_for_gap(gap_mm, *, field="gap_mm"):
    return (_checked_gap(gap_mm, field) + OVERTRAVEL_MM) / STROKE_MM


def held_width_mm(*, held_span_mm=None, gap_mm=None):
    """Resolve the width between pad contacts for a hypothetical pickup."""
    if held_span_mm is not None and gap_mm is not None:
        raise ValueError("Specify held_span_mm or legacy gap_mm, not both")
    if held_span_mm is None and gap_mm is None:
        raise ValueError("Specify held_span_mm between contacts (legacy gap_mm)")
    if held_span_mm is not None:
        return _checked_gap(held_span_mm, "held_span_mm")
    return _checked_gap(gap_mm, "gap_mm")


def joint_gap_mm(opening):
    return min(MAX_GAP_MM, max(0.0, STROKE_MM * opening - OVERTRAVEL_MM))


def at_closed_stop(opening):
    """For measured finger joints only. A controller target of zero is not feedback."""
    return math.isclose(opening, OVERTRAVEL_MM / STROKE_MM, abs_tol=1e-6)


def measured_joints(obs):
    # custom10 also supplies a robodojo compatibility alias. Never use the
    # alias, task name, or magnitude of a reading to infer the convention.
    custom = (obs.get("additional_info") or {}).get("custom_benchmark")
    return isinstance(custom, dict) and custom.get("benchmark_id") == "custom10"


def closure_width_m(opening, *, measured):
    """Approximate span after settling. None leaves thin-object contact unresolved."""
    if not math.isfinite(opening) or not 0 <= opening <= 1:
        return None
    if measured:
        gap = joint_gap_mm(opening)
    else:
        # Official observations report the rate-limited control target. Preserve
        # the existing independent closure fit only here, never for OPEN.
        if opening <= 0.01:
            return None
        gap = min(MAX_GAP_MM, OFFICIAL_CLOSED_OFFSET_MM + OFFICIAL_CLOSED_SCALE_MM * opening)
    return round(gap / 1000, 4) if gap > 3.0 else None
