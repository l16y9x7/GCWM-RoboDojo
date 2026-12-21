"""Only the Lite display changes. The API's conditions and evidence remain usable."""
from copy import deepcopy

import pytest

from GCWM.lite_feedback import post_close_status
from GCWM.lite_phase_display import project_phase


def _stroke(**changes):
    return dict(dict(depth=.008, estimated_depth=-.015012309309488048,
                     lateral_error=.0003190896734783411, feasible=True, predicted_reached=True,
                     reached=False, blocked=False, steps_used=0, truncated=False, planned_steps=8,
                     primitive="insert", preview=True, status="needs_verification", detections={}),
                **changes)


def test_preview_does_not_report_a_failed_execution():
    row = _stroke(kinematics_reused=True, deeper_stroke_warning={"obstacle": "obstacle"})
    before = deepcopy(row)
    view = project_phase(row)
    assert view == {k: row[k] for k in ("primitive", "preview", "feasible", "predicted_reached",
                                        "planned_steps", "depth", "estimated_depth", "lateral_error",
                                        "deeper_stroke_warning")}
    assert row == before


def test_missing_contact_despite_geometry_and_changed_target():
    row = _stroke(feasible=False, predicted_reached=False, geometry_feasible=True, insert_ready=False,
                  reason="Target changed", action_allowed=False, approximate=False,
                  recovery={"action": "contact_check", "arm": "left", "step": 29})
    view = project_phase(row)
    assert view["geometry_feasible"] and not view["insert_ready"] and not view["feasible"]
    assert not view["action_allowed"] and not view["predicted_reached"]
    assert view["reason"] == row["reason"] and view["recovery"] == row["recovery"]


@pytest.mark.parametrize("steps,blocked,truncated", [(13, True, False), (0, False, True)])
def test_execution_failure_including_zero_step(steps, blocked, truncated):
    row = _stroke(preview=False, steps_used=steps, status="failed", blocked=blocked,
                  truncated=truncated, reason="Stopped", next_action="Check before resuming")
    view = project_phase(row)
    assert "predicted_reached" not in view and view["steps_used"] == steps
    for key in ("status", "preview", "reached", "blocked", "truncated", "reason", "next_action"):
        assert view[key] == row[key]


def test_endpoint_and_correction_cannot_confirm_seating():
    view = project_phase(_stroke(preview=False, steps_used=8, reached=True))
    assert view["reached"] and view["status"] == "needs_verification"
    assert "seating_confirmed" not in view
    row = _stroke(preview=False, steps_used=5, phase="align", correction_reached=True,
                  measurement={"step": 6, "error_m": .002}, detections={"camera": [123, 56]})
    view = project_phase(row)
    assert not view["reached"] and view["correction_reached"] and view["phase"] == "align"
    assert view["measurement"] == row["measurement"] and view["detections"] == row["detections"]


@pytest.mark.parametrize("confirmed", [True, None, False])
def test_marks_are_separate_from_seating(confirmed):
    status = "needs_verification" if confirmed is False else "ready"
    row = dict(status=status, arm="right", purpose="release", step=15, contact_verified=True,
               seating_confirmed=confirmed, next="Check separation")
    if confirmed is False:
        row.update(reason="Drift", seat={"status": "contradicted", "reason": "Drift"})
    view = project_phase(row)
    assert list(view)[:3] == ["purpose", "contact_verified", "seating_confirmed"]
    assert view["status"] == status and view["seating_confirmed"] is confirmed
    assert view["next"] == row["next"]
    if confirmed is False:
        assert view["seat"] == row["seat"] and repr(view).count("Drift") == 1


def test_grip_check_preserves_branch_fields_and_warnings():
    row = dict(status="ready", arm="left", step=17, basis="measured_geometry", ready=True,
               grasp_warnings={"left": "Width uncertainty"})
    view = project_phase(row)
    assert view["ready"] and view["grasp_warnings"] == row["grasp_warnings"]
    after = post_close_status("right", 18, "closure_stop", {"status": "possible_lag"})
    view = project_phase(after)
    assert view == after and view["review_first"] and not view["ready"]
    assert list(view).index("phase") < list(view).index("ready_scope") < list(view).index("ready")


def test_partial_or_unrelated_dictionaries_pass_through():
    for row in (dict(primitive="insert", preview=True, status="failed"),
                dict(status="ready", ready=True), dict(step=1, purpose="insert", arm="right")):
        assert project_phase(row) is row
