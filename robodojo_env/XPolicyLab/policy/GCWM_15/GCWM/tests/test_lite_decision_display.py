"""Default Lite wire only. Printouts must not rewrite Python or hide contradictions."""

import ast
from copy import deepcopy
import json

import pytest

from GCWM.arms import ArmResult
from GCWM.feedback import compact_display
from GCWM.lite_display import compact_print
from GCWM.lite_summary import build_summary
from GCWM.openai_runtime import _tool_result_text


def _claim():
    return dict(milestone="place", ok=True, accepted=True, milestone_id=2, evidence="gap 18 mm",
                plan_status="completed", acceptance=dict(milestone_id=2, step=12,
                    source="policy_self_check", verdict="approved", evidence_source="self_report",
                    reason="gap 18 mm", spacing_warning="No current reference.",
                    outline_advice=dict(step=12, refs=["A", "B"], advisory=True, edge_gap_mm=42,
                                        error_mm=6, spacing_review=dict(status="uncertain"))),
                checkpoint=dict(checkpoint_id="cp", milestone="place", milestone_id=2,
                                native_step=96, image_id="img", status="completed"))


def test_self_report_warning_is_not_a_second_approval():
    row = _claim()
    notice = {k: row["acceptance"][k] for k in ("milestone_id", "outline_advice", "spacing_warning")}
    payload = dict(milestone_notices=[notice], stdout=repr(row))
    before = deepcopy(payload)
    result = ArmResult(payload)
    wire = json.loads(_tool_result_text(result, lite=True))
    shown = ast.literal_eval(wire["stdout"])
    assert shown["accepted"] and shown["acceptance"]["evidence_source"] == "self_report"
    assert wire["stdout"].count("gap 18 mm") == 1 and "approved" not in wire["stdout"]
    assert shown["acceptance"]["outline_advice"] == "see milestone_notices[0]"
    assert wire["milestone_notices"][0]["outline_advice"]["edge_gap_mm"] == 42
    assert wire["milestone_notices"][0]["spacing_warning"] == "No current reference."
    assert shown["checkpoint"] == dict(checkpoint_id="cp", native_step=96, image_id="img")
    assert payload == before == result.result and row["acceptance"]["outline_advice"]["advisory"]
    assert json.loads(_tool_result_text(result))["stdout"] == compact_display(before["stdout"])


def test_same_goal_conflicting_review_and_new_measurement_survive():
    row = _claim()
    earlier = deepcopy(row["acceptance"])
    row["acceptance"]["outline_advice"]["edge_gap_mm"] = 41.9
    row["acceptance"].update(evidence_source="approach_gap", verdict="not_met",
                             reason="measured outside", next_check="recheck",
                             checks=[dict(measurement_id=3, field="gap_m", value_m=.042, error_m=.006)])
    row["checkpoint"].update(milestone_id=7, status="active")
    row.update(accepted=False, ok=False, plan_status="pending", reason="measured outside")
    shown = ast.literal_eval(compact_print(repr(row), notices=[earlier]))
    assert not shown["accepted"] and not shown["ok"]
    assert shown["evidence"] == "gap 18 mm" and shown["checkpoint"]["milestone_id"] == 7
    review = shown["acceptance"]
    assert review["reason"] == "measured outside" and review["next_check"] == "recheck"
    assert review["outline_advice"]["edge_gap_mm"] == 41.9
    assert review["checks"] == row["acceptance"]["checks"] and review["verdict"] == "not_met"


@pytest.mark.parametrize("change", ["suffix", "duplicate", "assignment", "json", "partial"])
def test_projection_never_reinterprets_code_or_partial_data(change):
    row = _claim()
    s = repr(row)
    text = dict(suffix=s+" # my comment", duplicate="{'accepted': False, "+s[1:],
                assignment="r = "+s, json=json.dumps(row), partial=s[:-4])[change]
    assert compact_print(text) == text


def test_history_retains_old_failure_and_wire_motion_units():
    history = dict(target="A", purpose="A", approach={"left": "line"}, geometry_version=1,
                   first_cell=1, last_cell=4, current_state=True, last_reason="obstructed", passed=2, failed=3)
    data = dict(preview_history=[history], motion=dict(action="insert", step=9, reached=True,
                estimated_depth=.007, lateral_error=.0018))
    before = deepcopy(data)
    wire = _tool_result_text(ArmResult(data), lite=True)
    assert '"purpose"' not in wire and '"last_failure_reason":"obstructed"' in wire
    # A preview after a move belongs to the new pose, not the previous one.
    summary = build_summary([dict(role="assistant"), dict(role="tool", content=wire)])
    for token in ('"estimated_depth_m":0.007', '"frame_step":9', '"lateral_error_m":0.0018', "obstructed"):
        assert token in summary
    assert data == before
    assert "purpose" in compact_print(repr([dict(history, purpose="other")]))

    from types import SimpleNamespace
    from GCWM.lite_summary import _current_evidence
    ledger = SimpleNamespace(records=[], preview_history=SimpleNamespace(summary=lambda **kw: [history]))
    line, = _current_evidence(ledger, 1, 9)
    assert '"last_failure_reason":"obstructed"' in line and '"passed":2' in line


def test_actual_order_and_scope_reach_the_model():
    contact = dict(status="ready", arm="left", purpose="insert", step=12,
                   contact_verified=True, seating_confirmed=None)
    grip = dict(status="post_close", arm="left", step=15, ready=False,
                ready_scope="close_only", phase="needs_review", next="Inspect both ends.")
    raw = repr(contact) + "\n" + repr(grip)
    c, g = compact_print(raw).splitlines()
    assert c.index("seating_confirmed") < c.index("status")
    assert g.index("phase") < g.index("ready_scope") < g.index("'ready'")
    assert ast.literal_eval(c) == contact and ast.literal_eval(g) == grip


def test_second_view_is_an_output_and_alternatives_keep_pair_ids():
    row = dict(index=0, step=7, status="unknown", evidence_id=None,
               reason="Unknown outline fields: ['second_view']")
    malformed = dict(row, reason="Unknown outline fields: ['second_view', 'other']")
    shown, other = ast.literal_eval(compact_print(repr([row, malformed])))
    assert shown["status"] == "unknown" and "output only" in shown["reason"]
    assert other["reason"] == malformed["reason"]
    options = dict(step=7, advisory=True, alternatives={"first": dict(step=7, advisory=True,
                   pairs=[("X", "Y")], status="unknown", reason="Occluded")})
    assert ast.literal_eval(compact_print(repr(options)))["alternatives"]["first"] == dict(
        pairs=[("X", "Y")], status="unknown", reason="Occluded")
    options["alternatives"]["first"]["step"] = 1
    assert compact_print(repr(options)) == repr(options)


def test_grouping_preserves_labels_and_separate_success():
    bad = dict(geometry_only=True, feasible=False, predicted_reached=False,
               paired_targets=1, stages=[], failed_stage="next_approach",
               next_approach_checked=True, reason="receiver collision")
    good = dict(bad, feasible=True, predicted_reached=True, selected_index=1, next_move={"left": "hold"})
    data = "left 20 " + repr(bad) + "\nleft 30 " + repr(bad) + "\n" + repr(good)
    one, two = compact_print(data).splitlines()
    batch = ast.literal_eval(one)
    assert [e["label"] for e in batch["per_call"]] == ["left 20", "left 30"]
    assert batch["common"]["failed_stage"] == "next_approach"
    assert "next_approach_checked" not in batch["common"]
    assert ast.literal_eval(two) == good


def test_duplicate_grasp_warning_only_if_identical_in_same_message():
    warning = {"left": "Inspect pads before movement. " * 3}
    row = dict(geometry_only=True, grasp_warnings=warning, feasible=True, predicted_reached=True)
    assert "see grasp_warnings" in compact_print(repr(row), warnings=warning)
    for different in (None, {"right": warning["left"]}, {"left": warning["left"]+"again"}):
        assert compact_print(repr(row), warnings=different) == repr(row)


@pytest.mark.parametrize("state,margin", [("borderline", -5.58), ("outside", -20.5)])
def test_axis_pass_cannot_hide_a_full_boundary_warning(state, margin):
    from GCWM.visual_batch import _OutlineResult
    raw = dict(index=1, step=22, advisory=True, status="conditional", axis=[0, 1],
               axis_gap_mm=-108.9, axis_error_mm=9.04, spacing_review={"status": "within"},
               containment=state, containment_margin_mm=margin, center_margin_mm=52.8,
               error_mm=11.68, containment_note="Centroid inside. Check full outline.")
    current = _OutlineResult(raw)
    for value in (raw, current):
        wire = _tool_result_text(ArmResult(dict(stdout=repr([value]))), lite=True)
        shown, = ast.literal_eval(json.loads(wire)["stdout"])
        for k in ("spacing_review", "axis_gap_mm", "axis_error_mm", "containment",
                  "containment_margin_mm", "center_margin_mm", "error_mm", "containment_note"):
            assert shown[k] == raw[k]
        assert "advisory" not in shown and dict(value) == raw


def test_labeled_numpy_outline_preserves_diagnostic_literals():
    raw = ("测量 [{'index': 0, 'step': 9, 'advisory': True, 'status': 'conditional', "
           "'containment_margin_mm': np.float64(-1.8), 'error_mm': np.float64(2.7), "
           "'note': 'np.float64(3.1)'}]")
    text = compact_print(raw)
    assert text.startswith("测量 ") and "advisory" not in text
    row, = ast.literal_eval(text[3:])
    assert (row["containment_margin_mm"], row["error_mm"], row["note"]) == (-1.8, 2.7, "np.float64(3.1)")
    for custom in (raw.replace("-1.8", "compute()"), raw.replace("测量", "return")):
        assert compact_print(custom) == custom
