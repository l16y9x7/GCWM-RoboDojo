"""Contact measurements from corresponding marks on the same RGB endpoint."""

from collections import OrderedDict
from itertools import combinations
from numbers import Real

import numpy as np

from . import geometry
from .contact import alignment_diagnosis
from .contact_identity import independently_visible


class ProjectionHistory:
    """Recognise pixels returned by public projection tools, even across Python cells.

    An exact copy is a prior. Never infer this from a small reprojection residual
    or proximity to a prediction: a real observation can agree arbitrarily well.
    """

    def __init__(self):
        self._pixels = OrderedDict()

    def remember(self, camera, rc):
        for row in np.atleast_2d(rc)[-4096:]:
            # Both normal Python lists and float32 arrays preserve provenance.
            for pixel in (row, row.astype(np.float32)):
                key = (camera, *map(float, pixel))
                self._pixels[key] = None
                self._pixels.move_to_end(key)
                if len(self._pixels) > 8192:
                    self._pixels.popitem(last=False)

    def copied(self, camera, rc):
        if not self._pixels:
            return False
        try:
            pixels = np.atleast_2d(np.asarray(rc, dtype=float))
        except (ValueError, TypeError, OverflowError):
            return False  # The geometry API validates malformed inputs.
        return pixels.shape[1:] == (2,) and any(
            (camera, *row) in self._pixels for row in pixels)


def check_precision(tolerance, axial_tolerance, pixel_error_px):
    if axial_tolerance is not None and tolerance is None:
        raise ValueError("axial_tolerance requires a lateral tolerance")
    for name, value in (("pixel_error_px", pixel_error_px), ("tolerance", tolerance),
                        ("axial_tolerance", axial_tolerance)):
        if value is None and name != "pixel_error_px":
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < np.inf:
            raise ValueError(f"{name} must be positive and finite")


def _agrees(fit, observations, threshold):
    points = [fit["tip_xyz"], fit["surface_xyz"]]
    try:
        return all(np.linalg.norm(geometry.project(view, points) - marks, axis=1).max() <= threshold
                   for view, marks in observations)
    except ValueError:
        return False


def _rank(fit, tolerance, axial_tolerance):
    return geometry.precision_rank(
        fit["distinct"], fit["lateral_error_m"], fit["error_m"], fit["position_error_m"],
        tolerance, axial_tolerance)


def _best(views, direction, pixels, tolerance, axial_tolerance):
    # Triangulation minimizes distances to rays in metres. A distant camera can
    # pull the joint fit away from close views even when all pixels agree with
    # a two-view estimate. Validate every candidate against every supplied view.
    full = geometry.approach_gap(list(views.values()), direction, pixels)
    full.update(cameras=list(views), pixel_error_px=pixels)
    if "position_error_m" in full:
        full["distinct"] = geometry.marks_distinct(views.values(), pixels)
    if len(views) <= 2 or "max_reprojection_error_px" not in full:
        return full
    limit = min(5., 2 * pixels)
    valid = []
    if "position_error_m" in full and full["max_reprojection_error_px"] <= limit:
        valid.append(full)
    for names in combinations(views, 2):
        selected = [views[n] for n in names]
        trial = geometry.approach_gap(selected, direction, pixels)
        if "position_error_m" in trial and _agrees(trial, views.values(), limit):
            trial.update(cameras=list(names), pixel_error_px=pixels,
                         distinct=geometry.marks_distinct(selected, pixels))
            valid.append(trial)
    if not valid:
        return dict(status="unknown", reason="Camera marks disagree. Recheck all views.",
                    cameras=list(views), pixel_error_px=pixels)
    return min(valid, key=lambda fit: _rank(fit, tolerance, axial_tolerance))


def _refine(views, raw, direction, tolerance, axial_tolerance, image_for):
    from .landmarks import refine_marks

    refined = {}
    pixels = 0.
    failure = "Two clear views of both corners required"
    for name, (view, marks) in views.items():
        try:
            image = image_for(name)
        except (ValueError, KeyError, OSError):
            return raw, f"{name} original image unavailable"
        if np.shape(image) != (*view.shape, 3):
            return raw, f"{name} needs original-resolution RGB"
        result = refine_marks(image, marks, raw["pixel_error_px"])
        if not result["refined"]:
            failure = f"{name} {result['reason']}"
            continue
        pixels = max(pixels, result["pixel_error_px"])
        refined[name] = view, result["rc"]
    if len(refined) < 2:
        return raw, failure
    fit = _best(refined, direction, pixels, tolerance, axial_tolerance)
    if ("position_error_m" not in fit or not fit["distinct"]
            or not _agrees(fit, refined.values(), min(pixels, 1.))):
        return raw, "Refined corners disagree across views"
    # Two internally consistent but incompatible reconstructions need new evidence.
    shifts = [np.linalg.norm(np.subtract(fit[key], raw[key])) for key in ("tip_xyz", "surface_xyz")]
    if (np.greater(shifts, raw["position_errors_m"]).any()
            or not _agrees(fit, views.values(), min(5., 2 * raw["pixel_error_px"]))):
        reason = "Original and refined landmarks disagree. Check correspondence in all views."
        return dict(status="unknown", reason=reason, cameras=raw["cameras"],
                    pixel_error_px=raw["pixel_error_px"]), reason
    # A sharper corner can still lose parallax if another camera drops out.
    # Never trade away an individual feature's precision or prefer an easier fit.
    if (fit["lateral_error_m"] > raw["lateral_error_m"] or fit["error_m"] > raw["error_m"]
            or np.greater(fit["position_errors_m"], raw["position_errors_m"]).any()
            or _rank(fit, tolerance, axial_tolerance) >= _rank(raw, tolerance, axial_tolerance)):
        return raw, "Refinement did not improve spatial precision"
    # Carry actual corner matches, not the input seeds, to the evidence ledger.
    fit["_refined_rc"] = {name: np.asarray(marks).tolist()
                          for name, (_, marks) in refined.items()}
    return fit, None


def measure_gap(views, direction, pixel_error_px, *, tolerance=None, axial_tolerance=None,
                image_for=None, projections=None):
    """Choose a consistent camera set. Refinement requires opt-in and original RGB."""
    check_precision(tolerance, axial_tolerance, pixel_error_px)
    copied = [name for name, (_, marks) in views.items()
              if projections is not None and projections.copied(name, marks)]
    prediction = bool(copied) and len(views) - len(copied) < 2
    if prediction:
        # A round trip through project cannot justify tighter uncertainty.
        pixel_error_px = max(2., pixel_error_px)
    elif copied:
        views = {name: pair for name, pair in views.items() if name not in copied}
    fit = _best(views, direction, float(pixel_error_px), tolerance, axial_tolerance)
    if image_for is not None:
        fit["refined"] = False
        if "position_error_m" in fit:
            fit, reason = _refine(views, fit, direction, tolerance, axial_tolerance, image_for)
            fit["refined"] = reason is None
            if reason:
                fit["refinement_reason"] = reason
    if copied:
        fit["projected_views"] = copied
        if prediction and not fit.get("refined"):
            fit.update(status="predicted", provenance="projection", precision_ok=False,
                       alignment="unknown", reason="Projected pixels are not a visual recheck.",
                       next_action="Mark both visible features in two original images or "
                                   "use refine=True on matching visible corners.")
            fit.pop("lateral_delta_xyz", None)
            return fit
    if tolerance is not None:
        diagnosis = alignment_diagnosis(fit, tolerance)
        reason = diagnosis.pop("reason", None)
        if reason and reason != fit.get("reason"):
            fit["alignment_reason"] = reason
        fit.update(diagnosis)
        fit["precision_ok"] = bool(
            "lateral_error_m" in fit and fit["lateral_error_m"] <= tolerance
            and (axial_tolerance is None or fit["error_m"] < axial_tolerance))
        if "position_errors_m" in fit and not independently_visible(fit):
            # A standalone measurement has no independent tip or target registration.
            fit.update(precision_ok=False, alignment="uncertain",
                       alignment_reason="The two landmarks cannot be identified separately",
                       next_action="Hold position. Mark both features from a clearer angle.")
        if not fit["precision_ok"] and "next_action" not in fit:
            fit["next_action"] = "Hold the working pose. Confirm depth from another view."
    return fit
