"""Show the current decision first in Lite stdout. Never change a skill result."""


def _first(row, keys):
    # Unknown diagnostics and their original values always survive.
    return {k: row[k] for k in keys.split() if k in row} | row


def _insert(row):
    view = row.copy()
    if view.get("detections") == {}:
        del view["detections"]
    view.pop("kinematics_reused", None)
    if row["preview"]:
        # A preview initializes the execution fields without moving. Its two
        # decisions are geometric feasibility and predicted endpoint accuracy.
        if (row.get("steps_used") == 0 and row.get("reached") is False
                and not row.get("blocked") and not row.get("truncated")):
            for key in ("steps_used", "reached", "blocked", "truncated"):
                view.pop(key, None)
            if view["status"] == "needs_verification":
                del view["status"]
        result = "feasible predicted_reached geometry_feasible insert_ready action_allowed planned_steps"
    else:
        # A successful prediction is obsolete once there is actual feedback,
        # including a stall. Keep a rejected plan, the real zero and its cause.
        if (row.get("feasible") is True and row.get("predicted_reached") is True
                and (row["steps_used"] or row.get("blocked") or row.get("truncated"))):
            del view["feasible"], view["predicted_reached"]
        result = "correction_reached reached steps_used blocked truncated status"
    return _first(view, f"primitive preview phase {result} reason recovery next_action next "
                  "alignment depth estimated_depth lateral_error")


def project_phase(row: dict) -> dict:
    """Project complete insert, contact and grip reports. Leave other prints alone."""
    status = row.get("status")
    if (row.get("primitive") == "insert" and type(row.get("preview")) is bool
            and status in ("needs_verification", "failed")
            and {"feasible", "predicted_reached", "steps_used", "reached"} <= row.keys()):
        return _insert(row)
    if row.get("arm") not in ("left", "right") or "step" not in row:
        return row
    if (row.get("purpose") in ("insert", "release")
            and {"contact_verified", "seating_confirmed", "status"} <= row.keys()):
        # status == ready is a branch condition for the marks, not a statement
        # about support. Show unknown seating just as prominently as a verdict.
        view = _first(row, "purpose contact_verified seating_confirmed scope arm step status")
        seat = row.get("seat")
        if isinstance(seat, dict) and row.get("reason") and row["reason"] == seat.get("reason"):
            del view["reason"]
        return view
    if status == "post_close" and "phase" in row and row.get("ready") is False:
        return _first(row, "status arm step phase review_first follow_status next ready_scope ready")
    if status == "ready" and row.get("ready") is True and row.get("basis") == "measured_geometry":
        # The pre-close boolean already carries this exact status.
        view = _first(row, "arm step ready basis")
        del view["status"]
        return view
    return row
