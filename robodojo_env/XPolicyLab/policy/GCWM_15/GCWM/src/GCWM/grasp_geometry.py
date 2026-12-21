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
# For measured flat faces only, trade some of the existing tip reserve for
# transverse support. Require at least the area of a reserve-sized square and
# never trade away more than half the reserve in either dimension.
_RESERVE_MM = _FINGERTIP_X_MM - _PAD_X_MM[1]
# Lite may use a nominally supported point when only the uncertainty band
# grazes a pad limit. This margin never applies to jaw clearance or span.
_PAD_EDGE_MM = 1.0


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
    """Copy world marks (m), width, error and optional measured flat strips (mm)."""
    import numpy as np

    keys = {"contacts", "width_mm", "error_mm"}
    if not isinstance(grasp, dict) or set(grasp) not in (keys, keys | {"surface_mm"}, keys | {"fingertip"}):
        raise ValueError("grasp requires contacts, width_mm and error_mm, optionally surface_mm or fingertip")
    if type(grasp.get("fingertip", False)) is not bool:
        raise ValueError("grasp fingertip must be a boolean")
    # Preserve booleans in mixed numeric lists until each coordinate has been checked.
    points = np.asarray(grasp["contacts"], dtype=object)
    if points.shape != (2, 3):
        raise ValueError("grasp contacts must be two world XYZ points in metres")
    contacts = [[_number(v, "contacts") for v in row] for row in points]
    width = _number(grasp["width_mm"], "width_mm")
    error = _number(grasp["error_mm"], "error_mm")
    if width <= 0 or error < 0:
        raise ValueError("grasp requires width_mm > 0 and error_mm >= 0")
    data = dict(contacts=contacts, width_mm=width, error_mm=error)
    if grasp.get("fingertip"):
        data["fingertip"] = True
    if "surface_mm" in grasp:
        face = grasp["surface_mm"]
        if not isinstance(face, dict) or set(face) != {"along", "height"}:
            raise ValueError("surface_mm requires along (world XYZ vector) and height in mm")
        vector = np.asarray(face["along"], dtype=object)
        if vector.shape != (3,):
            raise ValueError("surface_mm.along must be a world XYZ vector in mm")
        along = [_number(v, "surface_mm.along") for v in vector]
        height = _number(face["height"], "surface_mm.height")
        length = math.hypot(*along)
        if height <= _EPS_MM or not _EPS_MM < length < math.inf:
            raise ValueError("surface_mm requires nonzero along and positive height")
        data["surface_mm"] = dict(along=along, height=height)
    return data


def _strip_axes(face, local, rotation):
    """Return the near-to-far vector and absolute transverse half-extents."""
    import numpy as np

    along = np.asarray(face["along"]) @ rotation
    across = np.cross(along, local[1] - local[0])
    norm = math.hypot(*across)
    if not math.isfinite(norm) or norm <= _EPS_MM:
        return None
    return along, np.abs(across / norm) * (face["height"] / 2)


def _strip_advance(x, z, error, along, half):
    """Least advance giving common supported area on both physical pads."""
    from .hosts.robodojo_kinematics import IK_ROT_TOL_DEG

    # Both rectangle axes must lie in the pad plane to within the orientation
    # tolerance. Increasing the measurement error cannot excuse a tilted face.
    skew = math.hypot(along[1] / math.hypot(*along), half[1] / math.hypot(*half))
    if along[0] <= 0 or skew > math.sin(math.radians(IK_ROT_TOL_DEG)) + 1e-12:
        return None, "Align both pads with the measured flat faces and point along near to far."

    # Inscribe, rather than circumscribe, each projected rectangle. A tilted
    # near edge costs depth, and an inclined strip costs transverse support.
    near = max(x) + half[0] + error
    far = min(x) + along[0] - half[0] - error
    bottom = max(-_PAD_HALF_Z_MM, max(z) + max(0., along[2]) - half[2] + error)
    top = min(_PAD_HALF_Z_MM, min(z) + min(0., along[2]) + half[2] - error)
    height = top - bottom
    floor = max(_RESERVE_MM / 2, 2 * error)
    if height + _EPS_MM < floor:
        return None, "Insufficient common transverse support. Recenter or change grasp."
    needed = max(floor, _RESERVE_MM ** 2 / height)
    if far - near + _EPS_MM < needed:
        return None, "Insufficient measured face depth for both pads. Choose another grasp."
    return near + needed - _FINGERTIP_X_MM, None


def _fit(grasp, tcp, rotation, gap_mm, phase, *, edge_notes=None, diagnostics=None):
    """One fit calculation for entry, live closure and axial clearance diagnostics."""
    import numpy as np

    def reject(code, reason, required=math.inf, *, prior_depth=None):
        if diagnostics is not None:
            diagnostics["code"] = "pad_depth" if prior_depth else code
            if prior_depth:
                diagnostics["also"] = code
        return required, None, prior_depth or reason

    # Each row is a world displacement. The columns of rotation are the local
    # pointing, closing and transverse axes expressed in world coordinates.
    local = (np.asarray(grasp["contacts"]) - tcp) @ rotation * 1000
    if not np.isfinite(local).all():
        return reject("geometry", "Invalid grasp geometry. Remeasure contacts and hand pose.")
    x, y, z = local.T
    error = grasp["error_mm"]
    strip = None
    nearest = min(x)
    center = (y[0] + y[1]) / 2
    bias = abs(center)
    if "surface_mm" in grasp:
        strip = _strip_axes(grasp["surface_mm"], local, rotation)
        if strip is None:
            return reject("surface", "Mark opposing flat faces and their near-to-far direction.")
        along, half = strip
        nearest += min(0., along[0]) - half[0]
        bias = max(bias, abs(center + along[1])) + half[1]
    span = abs(y[1] - y[0])
    required = max(grasp["width_mm"], span) + 2 * (bias + error)
    if diagnostics is not None and math.isfinite(required):
        # These are projections of supplied marks, never sensor feedback on closure.
        diagnostics.update(declared_width_mm=round(float(grasp["width_mm"]), 3),
                           contact_span_mm=round(float(span), 3), error_mm=round(float(error), 3),
                           required_gap_mm=round(float(required), 3))
    # On a checked two-stage path the free waypoint can be off-centre while
    # both contacts are still beyond the physical tips. The next segment checks
    # the true entry pose and gap. Never grant this exception to a correction.
    if phase == "waypoint" and nearest - error > _FINGERTIP_X_MM:
        return required, None, None
    if not math.isfinite(gap_mm) or gap_mm < 0:
        return reject("invalid_gap", "Missing a valid jaw gap. Check the opening before entry.", required)
    available = min(gap_mm, MAX_GAP_MM)
    if required > available + _EPS_MM:
        return reject(
            "insufficient_gap",
            f"Jaw gap {available:.2f} mm needs at least {required:.2f} mm "
            f"(offset {bias:.2f} mm, error {error:.2f} mm per side). " +
            ("Recenter, widen or compare a different grasp." if edge_notes is not None else
             "Recenter, widen or choose another grasp. Never narrow to pass collision checks."), required)
    lo, hi = _PAD_X_MM
    depth_issue = None

    def outside(pad, axis, value, low, high, *, check_upper=True):
        margin = min(value - low, high - value) if check_upper else value - low
        over = error - margin
        if over <= _EPS_MM:
            return False
        if (edge_notes is None or strip is not None or margin < -_EPS_MM
                or over > _PAD_EDGE_MM + _EPS_MM or 2 * error >= high - low):
            return True
        edge_notes.append(f"pad {pad} {axis} {value:.2f} ± {error:.2f} mm (+{over:.2f} mm)")
        return False

    for i in range(2):
        # Preserve the point-check contract (depth before transverse offset
        # for each pad). Still validate both axes before offering a range.
        if depth_issue is None and outside(i + 1, "depth", x[i], lo, hi,
                                           check_upper=strip is None and phase == "entry"):
            depth = f"Contact {i + 1} depth {x[i]:.2f} ± {error:.2f} mm"
            zone = f"[{lo:g}, {hi:g}] mm"
            depth_issue = (f"{depth} outside {zone}." if edge_notes is not None else
                           f"{depth} from TCP exceeds the stable pad zone {zone}. "
                           "Recheck entry depth and clearance before closing.")
        if outside(i + 1, "transverse", z[i], -_PAD_HALF_Z_MM, _PAD_HALF_Z_MM):
            return reject(
                "transverse",
                f"Contact {i + 1} transverse offset {z[i]:.2f} ± {error:.2f} mm "
                f"exceeds ±{_PAD_HALF_Z_MM:g} mm. Recenter on both pads.", required,
                prior_depth=depth_issue)
    # The two marks must be distinguishable on opposite sides of the jaw
    # centreline. An axial or transverse pair cannot establish an opposing grasp.
    if (min(y) >= -error - _EPS_MM or max(y) <= error + _EPS_MM
            or span + _EPS_MM < math.hypot(x[1] - x[0], z[1] - z[0])):
        return reject(
            "opposing_contacts",
            f"Contacts span {span:.2f} mm along the closing axis with {bias:.2f} mm "
            f"offset and {error:.2f} mm uncertainty. Mark opposing faces and align the jaws.", required,
            prior_depth=depth_issue)

    # A nominal point on the reserved end of each finger can justify a
    # *trial*, never a stable grasp. Gap and opposing contacts already passed.
    # Keep the full transverse margin, and reject errors spanning the entire
    # tip region. The depth uncertainty may still extend beyond the tips.
    if (depth_issue and edge_notes is not None and strip is None and phase == "entry"
            and min(x) > hi + _EPS_MM and max(x) < _FINGERTIP_X_MM - _EPS_MM
            and 2 * error < _RESERVE_MM and max(abs(z)) + error <= _PAD_HALF_Z_MM + _EPS_MM):
        if grasp.get("fingertip"):
            return required, None, None
        if diagnostics is not None:
            diagnostics["tip_margin_mm"] = round(float(_FINGERTIP_X_MM - max(x)), 3)

    minimum = max(x) + error - hi
    maximum = min(x) - error - lo
    if strip is not None and phase == "entry":
        minimum, issue = _strip_advance(x, z, error, *strip)
        if issue:
            return reject("surface_support", issue, required, prior_depth=depth_issue)
        if minimum > _EPS_MM and depth_issue is None:
            depth_issue = ("Insufficient depth for common pad overlap after measurement error. "
                           "Recheck clearance or choose another grasp.")
    window = (float(minimum), float(maximum)) if minimum <= maximum + _EPS_MM else None
    if diagnostics is not None and depth_issue:
        diagnostics["code"] = "pad_depth"
    return required, window, depth_issue


def grasp_bounds(grasp, tcp, rotation, *, diagnostics=None):
    """Required gap and possible axial shifts at maximum opening, independent of collision."""
    required, window, _ = _fit(grasp, tcp, rotation, MAX_GAP_MM, "entry", diagnostics=diagnostics)
    return float(required), window


def grasp_advance_mm(grasp, tcp, rotation):
    """Signed TCP translations along the fingers that satisfy contact geometry.

    Return None if no axial correction can work. Gap and path still need preflight.
    """
    return grasp_bounds(grasp, tcp, rotation)[1]


def grasp_required_gap_mm(grasp, tcp, rotation):
    """Minimum opening for the declared width, measured faces, bias and error."""
    return grasp_bounds(grasp, tcp, rotation)[0]


def assess_grasp(grasp, tcp, rotation, gap_mm, *, phase="entry", lite_mode=False, diagnostics=None):
    """Separate failed fit from uncertain margins. In Lite both are advisory."""
    if diagnostics is not None:
        diagnostics.clear()
    notes = [] if lite_mode else None
    _, window, issue = _fit(grasp, tcp, rotation, gap_mm, phase, edge_notes=notes, diagnostics=diagnostics)
    if not issue and lite_mode and phase == "entry" and grasp.get("fingertip"):
        return None, ("Fingertip trial only. Check both pads and overlap in the current view. "
                      "After closing, test a short lift and check object following before carrying.")
    if issue and diagnostics is not None and math.isfinite(gap_mm):
        diagnostics["entry_gap_mm"] = round(float(gap_mm), 3)
    if not issue and notes:
        return None, "Only uncertainty crosses the limit on " + ", ".join(notes) + ". Judge visually."
    if issue and phase == "entry" and window and all(map(math.isfinite, window)):
        # Round inwards. The shared interval is a geometric constraint, not a clear route.
        low, high = math.ceil(window[0] * 100) / 100, math.floor(window[1] * 100) / 100
        if low <= high and (low > 0 or high < 0):
            direction = [round(float(row[0]), 4) for row in rotation]
            if diagnostics is not None:
                diagnostics.update(tcp_shift_mm=[low, high], axis=direction,
                                   checked_tcp_xyz=[round(float(v), 6) for v in tcp])
            shift = f"TCP shift [{low:g}, {high:g}] mm along world axis {direction}"
            issue += (f" Optional {shift}." if lite_mode else
                      f" Pad fit only: {shift} from the checked pose. Recheck path and clearance.")
    return issue, None


def grasp_issue(grasp, tcp, rotation, gap_mm, *, phase="entry"):
    """Return the first reason an entry would miss the pads, or None if it fits."""
    return assess_grasp(grasp, tcp, rotation, gap_mm, phase=phase)[0]
