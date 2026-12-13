"""Check each measured contact against independent, world-frame landmarks."""

import numpy as np


def _points_and_errors(m):
    points = np.asarray([m["tip_xyz"], m["surface_xyz"]], dtype=float)
    spatial = np.asarray(m["position_errors_m"], dtype=float)
    lateral = np.asarray(m.get("lateral_errors_m", spatial), dtype=float)
    if (points.shape != (2, 3) or not np.isfinite(points).all()
            or spatial.shape != (2,) or lateral.shape != (2,)
            or not np.isfinite([spatial, lateral]).all()
            or np.any(spatial < 0) or np.any(lateral < 0)):
        raise ValueError("Invalid landmark measurement")
    lateral = np.minimum(spatial, lateral)
    # A legacy record may have only the pair's transverse bound. It caps the
    # individual bounds, but cannot be presumed to split evenly between them.
    total = float(m.get("lateral_error_m", lateral.sum()))
    if not 0 <= total < np.inf:
        raise ValueError("Invalid transverse uncertainty")
    return points, spatial, np.minimum(lateral, total), total


def _separated(m):
    return m.get("distinct_views", int(m.get("distinct", False))) > 0


def independently_visible(m):
    """One clear projection suffices when the two 3D bounds are also disjoint."""
    distance = np.linalg.norm(np.subtract(m["tip_xyz"], m["surface_xyz"]))
    return _separated(m) and distance > 0 and (
        m.get("distinct", False) or distance > sum(m["position_errors_m"]))


def _distances(delta, axis):
    along = delta @ axis
    return (np.linalg.norm(delta, axis=-1),
            np.linalg.norm(delta - np.expand_dims(along, -1) * axis, axis=-1))


def _check_pair(index, m, reference, axis, tolerance, prior, repeated):
    points, spatial, lateral, transverse = _points_and_errors(m)
    independent = independently_visible(m)
    anchors = []
    if index == 0:
        anchors.append((None, True))  # Nominal tip and entry, without pixel bounds.
    # The prior's pixel separation was verified at capture. Its transformed
    # tip can now coincide exactly with the entrance after a valid approach.
    if prior is not None and _separated(prior):
        anchors.append((prior, not prior.get("conflict_only", False)))
    if repeated is not None:
        anchors.append((repeated, False))

    supported = False
    for source, independent_source in anchors:
        if source is None:
            anchor, old_transverse = reference, 0.
            old_spatial = old_lateral = np.zeros(2)
            allowance = tolerance
        else:
            anchor, old_spatial, old_lateral, old_transverse = _points_and_errors(source)
            # The two observations of a rigid tip must overlap after the wrist transform.
            # Insertion clearance only applies to the entrance in this comparison.
            allowance = (0., tolerance)
        # Each match gets only its own uncertainty. A shared translation can
        # leave measured tip-to-entry alignment unchanged.
        residual, sideways = _distances(points - anchor, axis)
        radii = spatial + old_spatial
        widths = lateral + old_lateral
        mismatch = (residual > radii + allowance) | (sideways > widths + allowance)
        if source is not None and source.get("tip_only", False) and not mismatch[0]:
            continue  # Never test or certify a new entrance against the previous target.
        if mismatch.any():
            which = "tip" if mismatch[0] else "entrance"
            return dict(alignment="unknown",
                        reason=f"Pair {index + 1}: {which} conflicts with its registered position",
                        next_action="Hold position and recheck the grasp and landmark identities.")
        if independent or not independent_source:
            continue

        # Coincidence can be genuine at contact. Require independent anchors
        # that support both points individually and the fit between them.
        delta = anchor[1] - anchor[0]
        _, offset = _distances(delta, axis)
        axial = m.get("error_m", spatial.sum())
        if (np.all(residual <= radii) and np.all(sideways <= widths)
                and offset + max(transverse, old_transverse) <= tolerance
                and abs(delta @ axis) <= axial + old_spatial.sum()):
            supported = True

    if not independent and not supported:
        return dict(alignment="uncertain",
                    reason=f"Pair {index + 1}: tip and entrance cannot be verified independently",
                    next_action="Hold position. Mark both features from a clearer angle.")
    return None


def validate_identities(measurements, predicted, entry, axis, tolerance, *, previous=None,
                        same_step=None):
    """Check identities before moving. Return a refusal or None.

    Pair zero has a registered rigid tip and a separate world target. Any previous
    measurements must be from the same grasp, ordered by the same pair names, with
    tips transformed to the current pose and entrances kept in the world frame.
    Same-step marks constrain identity but cannot establish a coincidence.
    """
    invalid = dict(alignment="unknown", reason="Missing or invalid contact landmarks",
                   next_action="Remeasure each tip and its entrance in current views.")
    try:
        reference = np.asarray([predicted, entry], dtype=float)
        axis = np.asarray(axis, dtype=float)
        length = np.linalg.norm(axis)
        if (not measurements or reference.shape != (2, 3) or not np.isfinite(reference).all()
                or axis.shape != (3,) or not 0 < length < np.inf or not 0 < tolerance < np.inf
                or any(group is not None and len(group) != len(measurements)
                       for group in (previous, same_step))):
            return invalid
        axis = axis / length
        for index, m in enumerate(measurements):
            prior = None if previous is None else previous[index]
            repeated = None if same_step is None else same_step[index]
            issue = _check_pair(index, m, reference, axis, tolerance, prior, repeated)
            if issue is not None:
                return dict(issue, pair_index=index)
    except (KeyError, TypeError, ValueError):
        return invalid
    return None
