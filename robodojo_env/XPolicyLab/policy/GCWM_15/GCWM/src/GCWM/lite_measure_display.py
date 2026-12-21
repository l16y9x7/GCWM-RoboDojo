"""Model-facing outline estimates. Selection and verification use the original rows."""

_SENSITIVITY = "Fixed marks at stated heights. Sensitivity per +1 mm in A,B order."


def _fit(fit, *, boundary):
    shown = dict(fit)
    if shown.get("advisory") is True:
        del shown["advisory"]
    if (boundary and "edge_gap_mm" in shown
            and shown["edge_gap_mm"] == shown.get("containment_margin_mm")):
        del shown["edge_gap_mm"]
    return shown


def project_measurement(row: dict) -> dict:
    """Show the requested outline relation in candidates and verification advice."""
    if not isinstance(row, dict) or "step" not in row:
        return row
    if (row.get("status") == "unknown" and "index" in row and row.get("evidence_id") is None
            and "evidence_id" in row and isinstance(row.get("reason"), str)):
        shown = row.copy()
        del shown["evidence_id"]
        if shown["reason"] in ("_candidate() got an unexpected keyword argument 'second_view'",
                               "Unknown outline fields: ['second_view']"):
            shown["reason"] = "second_view is output only. Use a separate row per camera."
        return shown
    if row.get("advisory") is True and isinstance(row.get("alternatives"), dict):
        options = row["alternatives"]
        if options and all(isinstance(v, dict) and v.get("advisory") is True
                           and v.get("step") == row["step"] and "status" in v for v in options.values()):
            return dict(row, alternatives={
                name: {k: v for k, v in option.items() if k not in ("step", "advisory")}
                for name, option in options.items()
            })
    if (row.get("advisory") is not True
            or not ("index" in row or "refs" in row)
            or row.get("status", "conditional") != "conditional"
            or row.get("evidence_id") is not None):
        return row

    axis = {"axis_gap_mm", "axis_error_mm", "axis"} <= row.keys()
    review = row.get("spacing_review")
    spacing = axis or (isinstance(review, dict) and {"edge_gap_mm", "error_mm"} <= row.keys())
    if not spacing and not {"containment_margin_mm", "error_mm"} <= row.keys():
        return row

    # The flag is constant for outline estimates. The requested relation,
    # its error, competing hypotheses and assumptions determine what to do.
    boundary = "boundary" in row and not spacing
    shown = _fit(row, boundary=boundary)
    shown.pop("evidence_id", None)
    if spacing:
        # A projected gap can pass even when the centroid is inside and the
        # footprint crosses the boundary. Those are two independent results.
        omit = set()
        if not row.get("containment_note"):
            omit.update(("containment", "containment_margin_mm", "center_margin_mm"))
            if axis:
                omit.add("error_mm")
        if axis:
            omit.update(("edge_gap_mm", "closest_xy_m"))
        shown = {key: value for key, value in shown.items() if key not in omit}

    if isinstance(review, dict):
        if "required_mm" in review and review["required_mm"] == row.get("limits_mm"):
            shown.pop("limits_mm", None)
        if (review.get("status") == "uncertain" and review.get("unresolved")
                and review.get("finding") == "The estimate alone cannot confirm spacing."):
            shown["spacing_review"] = {k: v for k, v in review.items() if k != "finding"}

    for key in ("second_view", "graph_check"):
        other = row.get(key)
        if isinstance(other, dict):
            shown[key] = _fit(other, boundary=boundary)

    # Preserve the sign convention and any qualifiers (missing matches, z error).
    assumption = row.get("assumption")
    if isinstance(assumption, str) and assumption.startswith(_SENSITIVITY) and row.get("height_sensitivity"):
        shown["assumption"] = "Fixed marks. Height +1 mm (A,B)." + assumption[len(_SENSITIVITY):]

    observer = row.get("observer_option")
    if isinstance(observer, dict) and observer.get("step") == row["step"]:
        shown["observer_option"] = {k: v for k, v in observer.items() if k != "step"}
    return shown
