"""Check two load-bearing contacts against the open X5 jaws in the pad frame."""

import math
from numbers import Real

from .gripper import MAX_GAP_MM

# The pads span roughly 130..155 mm from link6 with the TCP at 145 mm.
# Reserve 5 mm at each end and stay inside the narrow part of the finger.
_PAD_X_MM = (-10.0, 5.0)
_FINGERTIP_X_MM = 10.0  # Physical end, 155 mm from link6, TCP at 145 mm.
_PAD_HALF_Z_MM = 8.0
_EPS_MM = 1e-8  # Roundoff at an inclusive boundary after rotating world coordinates.


def _number(value, name):
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            x = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(x):
                return x
    raise ValueError(f"grasp {name} must be a finite number")


def normalize_grasp(grasp):
    """Copy the two world points (m), maximum entry width and error budget (mm)."""
    import numpy as np

    if not isinstance(grasp, dict) or set(grasp) != {"contacts", "width_mm", "error_mm"}:
        raise ValueError("grasp requires exactly contacts, width_mm and error_mm")
    # Preserve booleans in mixed numeric lists until each coordinate has been checked.
    points = np.asarray(grasp["contacts"], dtype=object)
    if points.shape != (2, 3):
        raise ValueError("grasp contacts must be two world XYZ points in metres")
    contacts = [[_number(v, "contacts") for v in row] for row in points]
    width = _number(grasp["width_mm"], "width_mm")
    error = _number(grasp["error_mm"], "error_mm")
    if width <= 0 or error < 0:
        raise ValueError("grasp requires width_mm > 0 and error_mm >= 0")
    return dict(contacts=contacts, width_mm=width, error_mm=error)


def grasp_issue(grasp, tcp, rotation, gap_mm, *, phase="entry"):
    """Return the first reason an entry would miss the pads, or None if it fits."""
    import numpy as np

    # Each row is a world displacement. The columns of rotation are the local
    # pointing, closing and transverse axes expressed in world coordinates.
    local = (np.asarray(grasp["contacts"]) - tcp) @ rotation * 1000
    if not np.isfinite(local).all():
        return "Invalid grasp geometry. Remeasure both contacts and the hand pose."
    x, y, z = local.T
    error = grasp["error_mm"]
    # On a checked two-stage path the free waypoint can be off-centre while
    # both contacts are still beyond the physical tips. The next segment checks
    # the true entry pose and gap. Never grant this exception to a correction.
    if phase == "waypoint" and min(x) - error > _FINGERTIP_X_MM:
        return None
    span = abs(y[1] - y[0])
    bias = abs((y[0] + y[1]) / 2)
    required = max(grasp["width_mm"], span) + 2 * (bias + error)
    if not math.isfinite(gap_mm) or gap_mm < 0:
        return "Missing a valid jaw gap. Check the opening before entry."
    available = min(gap_mm, MAX_GAP_MM)
    if required > available + _EPS_MM:
        return (f"Jaw gap {available:.2f} mm needs at least {required:.2f} mm "
                f"(offset {bias:.2f} mm, error {error:.2f} mm per side). "
                "Recenter, widen or choose another grasp. Never narrow to pass collision checks.")
    lo, hi = _PAD_X_MM
    for i in range(2):
        # A waypoint or withdrawal may leave the contacts ahead of the fingertips.
        # It must still straddle the same faces and cannot overshoot the pad zone.
        if x[i] - error < lo - _EPS_MM or (phase == "entry" and x[i] + error > hi + _EPS_MM):
            return (f"Contact {i + 1} depth {x[i]:.2f} ± {error:.2f} mm from TCP "
                    f"exceeds the stable pad zone [{lo:g}, {hi:g}] mm. "
                    "Recheck entry depth and clearance before closing.")
        if abs(z[i]) + error > _PAD_HALF_Z_MM + _EPS_MM:
            return (f"Contact {i + 1} transverse offset {z[i]:.2f} ± {error:.2f} mm "
                    f"exceeds ±{_PAD_HALF_Z_MM:g} mm. Recenter on both pads.")
    # The two marks must be distinguishable on opposite sides of the jaw
    # centreline. An axial or transverse pair cannot establish an opposing grasp.
    if (min(y) >= -error - _EPS_MM or max(y) <= error + _EPS_MM
            or span + _EPS_MM < math.hypot(x[1] - x[0], z[1] - z[0])):
        return (f"Contacts span {span:.2f} mm along the closing axis with {bias:.2f} mm "
                f"offset and {error:.2f} mm uncertainty. Mark opposing faces and align the jaws.")
    return None
