"""A passing baseline is not a shift, and accepting marks does not establish seating."""

import ast
from unittest.mock import patch

import pytest

from GCWM._backend import ContactEvidenceRequired
from GCWM.arms import ArmToolkit
from GCWM.feedback import compact_display, compact_feedback_output
from GCWM.layout import layout_report

from .test_flat_release import placement  # noqa: F401
from .test_preview_layouts import segment, setup  # noqa: F401


@pytest.mark.parametrize("shifts", [[], [[0., -.05]]])
def test_only_baseline_passes_without_a_feasible_shift(setup, shifts):
    robot, env = setup
    # Padding overlaps, even though the hand path passes in both layouts.
    robot.protect("nearby", [.35, 0., .785], [.08, .08, .04], .01)
    report = robot.preview_layouts("base", [segment()], shifts)
    assert report["passing_indices"] == [0] and report["baseline_feasible"] is True
    assert report["passing_shift_indices"] == [] and report["any_shift_feasible"] is False
    assert report["relocation_verified"] is False and env.step_count == 0
    for i, row in enumerate(report["layouts"]):
        assert row["route"]["predicted_reached"] and not row["sweep"]["clear"]
        assert row["candidate_feasible"] is (i == 0)
        assert row["shift_feasible"] is False
    if shifts:
        assert "Only the stationary" in report["advice"]


@pytest.mark.parametrize("base_ok", [True, False])
def test_shift_indices_keep_original_positions_and_require_both_checks(base_ok):
    rows = [dict(sweep=dict(clear=clear, slide=bool(i))) for i, clear in
            enumerate((True, False, True, True))]
    routes = [dict(feasible=True, predicted_reached=ok) for ok in (base_ok, True, False, True)]
    report = layout_report("base", dict(layout_geometry=rows, routes=routes),
                           dict(obstacles={"base": {}}, payloads={}), 0)
    assert report["baseline_feasible"] is base_ok
    assert report["passing_indices"] == ([0, 3] if base_ok else [3])
    assert report["passing_shift_indices"] == [3] and report["any_shift_feasible"] is True
    assert [r["shift_feasible"] for r in report["layouts"]] == [False, False, False, True]
    assert [r["candidate_feasible"] for r in report["layouts"]] == [base_ok, False, False, True]
    assert "No slide passes" not in report["advice"]


@pytest.mark.parametrize("lite", [True, False])
def test_flat_support_is_usable_without_asserting_a_seated_fit(placement, lite):
    robot, _, marks = placement
    robot._lite_mode = lite
    waiting = robot.contact_check("right", "release")
    assert waiting["contact_verified"] is False and waiting["seating_confirmed"] is None
    result = robot.contact_check("right", "release", **marks())
    assert result["status"] == "ready" and result["contact_verified"] is True
    assert result["seating_confirmed"] is None and "seat" not in result
    assert "depth" in result["next"]
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize(("verdict", "confirmed"), [
    ("uncertain", None), ("confirmed", True), ("contradicted", False),
])
def test_contact_and_seating_evidence_are_reported_independently(placement, verdict, confirmed):
    robot, scene, marks = placement
    robot._lite_mode = True
    args = marks()
    args.update(edges={"edge": args["edges"]["near"]}, flat_support=False)
    insert = robot.contact_check("right", "insert", **args)
    assert insert["contact_verified"] is True and insert["seating_confirmed"] is None
    # Exercise the public verdict mapping independently of the RGB tracking tests.
    seat = dict(status=verdict, reason="sample", next="inspect")
    with patch("GCWM.seat_review.review_seat", return_value=(seat, None)):
        result = robot.contact_check("right", "release", **args)
    assert result["contact_verified"] is True
    assert result["seating_confirmed"] is confirmed
    assert result["seat"] == seat
    assert robot._ledger.records[-1].summary == result
    if confirmed is False:
        assert result["status"] == "needs_verification"
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == 0
    else:
        assert result["status"] == "ready"
        assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_contact_fields_reach_the_agent_with_compact_feedback(placement, tmp_path):
    robot, _, marks = placement
    robot._lite_mode = True
    args = marks()
    args["edges"] = {k: v.tolist() for k, v in args["edges"].items()}
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")
    request = {"code": f"print(robo.contact_check('right', 'release', **{args!r}))"}
    reply = tools.execute_tool("python", request).result
    result = ast.literal_eval(compact_display(compact_feedback_output(reply)["stdout"]))
    assert result["contact_verified"] is True and result["seating_confirmed"] is None
