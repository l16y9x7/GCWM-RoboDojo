"""Conservative RGB checks for a calibrated, fixed camera.

Frames are HxWx3 uint8 RGB arrays. ROIs are half-open (x0, y0, x1, y1)
in that camera's pixel coordinates. Use visible, discriminating object features.
Use a textured, fixed part of the fixture as an anchor. References are cropped
RGB arrays from independently labelled positive and opposite configurations,
under the same optics, fixture layout, and scale. Never use the candidate
frame as its own positive reference.

calibration = {"anchor": {"roi": box, "reference": RGB}, "checks": {...}}
Each state spec is {"roi": box, "expected": RGB, "opposite": RGB}.
Key checks: aligned, inserted, retained, rotated. inserted/retained require
a view resolving the seating depth while rotated must distinguish the required
direction and final angle. Merely imaging the wrist cannot establish either.
Kong checks: triplet (three {upright, face_up} pairs), neighbors (one upright
spec per bystander), draw_origin ({occupied, vacated}), replacement_position,
replacement_orientation. The calibration must include every bystander and
use references for the desired tile identities and positions in this layout.
Scores are visual matches conditional on these calibration assumptions.
"""

from operator import index

import numpy as np


class _MissingEvidence(ValueError):
    pass


def _rgb(value, *, reference=False):
    array = np.asarray(value)
    if reference and array.ndim == 3 and array.size and array.dtype.kind in "iu":
        if array.min() >= 0 and array.max() <= 255:
            array = array.astype(np.uint8, copy=False)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise _MissingEvidence("expected an HxWx3 uint8 RGB image")
    return array


def _crop(image, roi):
    x0, y0, x1, y1 = map(index, roi)
    h, w = image.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and
            x1 - x0 >= 4 and y1 - y0 >= 4):
        raise _MissingEvidence("ROI is out of bounds or too small")
    return image[y0:y1, x0:x1]


def _error(a, b):
    if a.shape != b.shape:
        raise _MissingEvidence("reference and ROI dimensions differ")
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(axis=2) / 255.


def _check_anchor(frame, spec):
    ref = _rgb(spec["reference"], reference=True)
    if float(ref.astype(float).std(axis=(0, 1)).max()) < 8:
        raise _MissingEvidence("anchor lacks spatial contrast")
    error = _error(_crop(frame, spec["roi"]), ref)
    if error.mean() > 0.035 or (error > 0.10).mean() > 0.06:
        raise _MissingEvidence("camera anchor moved, changed, or is obscured")


def _appearance(frame, spec):
    patch = _crop(frame, spec["roi"])
    expected = _rgb(spec["expected"], reference=True)
    opposite = _rgb(spec["opposite"], reference=True)
    contrast = _error(expected, opposite)
    informative = contrast > 0.10
    if informative.sum() < max(8, 0.04 * informative.size):
        raise _MissingEvidence("references are visually indistinguishable")
    errors = [_error(patch, ref) for ref in (expected, opposite)]
    scores = [float(err[informative].mean()) for err in errors]
    best = int(scores[1] < scores[0])
    candidate = errors[best]
    matches = (scores[best] <= 0.06 and scores[1-best] - scores[best] >= 0.05
               and float(candidate.mean()) <= 0.06
               and float((candidate[informative] > 0.12).mean()) <= 0.08)
    status = ("confirmed" if best == 0 else "contradicted") if matches else "unknown"
    return {"status": status, "expected_error": round(scores[0], 4),
            "opposite_error": round(scores[1], 4)}


def _prepare(frames, calibration, stages):
    frames = {name: _rgb(frames[name]) for name in stages}
    if len({frame.shape for frame in frames.values()}) != 1:
        raise _MissingEvidence("camera resolution changes between stages")
    for stage, frame in frames.items():
        try:
            _check_anchor(frame, calibration["anchor"])
        except _MissingEvidence as error:
            raise _MissingEvidence(f"{stage}: {error}") from error
    return frames, calibration["checks"]


def _result(checks, status, reason):
    return {"status": status, "checks": checks, "reason": reason}


def _aggregate(checks):
    for status, explanation in (("contradicted", "visible labelled opposite"),
                                ("unknown", "ambiguous visual evidence")):
        names = [name for name, check in checks.items() if check["status"] == status]
        if names:
            return _result(checks, status, f"{explanation}: {', '.join(names)}")
    return _result(checks, "confirmed", "all specified visible stages match")


def verify_key(frames, calibration):
    """Check alignment, visible seating depth, then retained depth and rotation."""
    checks = {}
    try:
        frames, specs = _prepare(frames, calibration, ("aligned", "inserted", "turned"))
        for label, stage in (("aligned", "aligned"), ("inserted", "inserted"),
                             ("retained", "turned"), ("rotated", "turned")):
            checks[label] = _appearance(frames[stage], specs[label])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return _result(checks, "unknown", f"missing or unusable evidence: {error}")
    return _aggregate(checks)


def verify_kong(frames, calibration):
    """Check tile states before contact, after retraction, and after drawing."""
    checks = {}
    try:
        frames, specs = _prepare(frames, calibration, ("before", "after_retract", "after_draw"))
        triplet, neighbors = specs["triplet"], specs["neighbors"]
        if len(triplet) != 3 or not len(neighbors):
            raise _MissingEvidence("expected three target tiles and visible bystanders")
        boxes = [tuple(tile["upright"]["roi"]) for tile in triplet]
        boxes.extend(tuple(tile["roi"]) for tile in neighbors)
        if len(set(boxes)) != len(boxes):
            raise _MissingEvidence("tile ROIs must identify different tiles")
        for i, tile in enumerate(triplet, 1):
            checks[f"target_{i}_before"] = _appearance(frames["before"], tile["upright"])
            for stage in ("after_retract", "after_draw"):
                checks[f"target_{i}_{stage}"] = _appearance(frames[stage], tile["face_up"])
        for i, tile in enumerate(neighbors, 1):
            for stage, frame in frames.items():
                checks[f"neighbor_{i}_{stage}"] = _appearance(frame, tile)
        origin = specs["draw_origin"]
        checks["draw_origin_before_draw"] = _appearance(frames["after_retract"], origin["occupied"])
        checks["draw_origin_after_draw"] = _appearance(frames["after_draw"], origin["vacated"])
        for label in ("replacement_position", "replacement_orientation"):
            checks[label] = _appearance(frames["after_draw"], specs[label])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return _result(checks, "unknown", f"missing or unusable evidence: {error}")
    return _aggregate(checks)
