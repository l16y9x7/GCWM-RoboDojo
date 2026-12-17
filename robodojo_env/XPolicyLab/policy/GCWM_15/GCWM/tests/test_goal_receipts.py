"""Only explicit numeric checks add evidence to the relevant graph goal."""

import pytest

from GCWM.placement import check_outcome

from .test_lite_placement import ITEM, _ledger, _measure


@pytest.mark.parametrize("gap,status", [(.035, "within"), (.076, "outside"), (.059, "borderline")])
def test_goal_keeps_numeric_receipt_without_changing_object_state_or_feedback(gap, status):
    ledger = _ledger()
    memory = ledger.memory
    _measure(ledger, gap_m=gap, error_m=.003, lateral_offset_m=.002, lateral_error_m=.0008)
    memory.begin_cell()
    before = memory.read("O1")["facts"]
    verdict = check_outcome(ledger, ITEM, "", 7, [
        dict(measurement_id=0, min_m=.02, max_m=.06),
        dict(measurement_id=0, field="lateral_offset_m", max_m=.005),
    ])
    approved = verdict["verdict"] == "approved"
    item = dict(ITEM, acceptance=verdict, status="completed" if approved else "active")
    memory.sync_plan(dict(milestones=[item], next_id=2))
    version = memory.version
    facts = memory.read("O1")["facts"]
    goal = facts.pop("goal/M2")
    before.pop("goal/M2")
    assert facts == before and memory.notice() is None
    assert goal["approved"] is approved
    assert goal["checks"] == [
        dict(measurement_id=0, field="gap_m", value_m=gap, error_m=.003, status=status, step=7),
        dict(measurement_id=0, field="lateral_offset_m", value_m=.002, error_m=.0008, status="within", step=7),
    ]
    # A revision removes the active receipt but preserves the original snapshot.
    verdict["checks"][0]["value_m"] = 0.
    assert memory.archive()["goals"][2]["checks"] == goal["checks"]
    memory.sync_plan(dict(milestones=[ITEM], next_id=2))
    assert "checks" not in memory.read("O1")["facts"]["goal/M2"]
    assert memory.read("O1", version)["facts"]["goal/M2"] == goal


def test_unavailable_measurement_has_no_numeric_value_and_ordinary_review_has_no_receipt():
    ledger = _ledger()
    _measure(ledger, source="projection")
    memory = ledger.memory
    for checks in ([dict(measurement_id=0, max_m=.05)], None):
        verdict = check_outcome(ledger, ITEM, "", 7, checks)
        memory.sync_plan(dict(milestones=[dict(ITEM, acceptance=verdict)], next_id=2))
        goal = memory.archive()["goals"][2]
        if checks:
            assert goal["checks"] == [dict(measurement_id=0, field="gap_m", status="unavailable", step=7)]
        else:
            assert "checks" not in goal
