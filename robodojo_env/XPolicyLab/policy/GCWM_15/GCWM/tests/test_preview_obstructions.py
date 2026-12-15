"""Stable proxy owners may explain a failure but can never grant path approval."""

import pytest

from GCWM.preview_history import PreviewHistory

OWNERS = {"rim": "O1", "section": "O1", "sleeve": "O2"}


def check(
    history,
    cell,
    proxy,
    *,
    owners=OWNERS,
    epoch=5,
    section="finger_tip",
    arm="right",
    body="gripper",
    progress=0.0,
    x=0.0,
    z=1.05,
    stage=None,
    segment=0,
    contact=None,
    passed=False,
    **kwargs,
):
    move = {arm: {"xyz": [x, 0.0, z], "path": "line"}}
    if stage:
        move["handoff"] = {"stage": stage}
    if contact:
        move["contact"] = dict(arm=arm, body=body, obstacle=contact, start=0.0)
    collision = dict(
        arm=arm, body=body, obstacle=proxy, path_progress=progress, hand_section=section
    )
    outcome = (
        {"feasible": True}
        if passed
        else dict(feasible=False, failed_segment=segment, collision=collision)
    )
    options = dict(
        target="shaft", purpose="approach", milestone_id=2, starts={arm: [0.0, 0.0, 0.90]}
    )
    return history.record(
        [outcome], [[move]], cell=cell, owner_ids=owners, physical_epoch=epoch, **(options | kwargs)
    )


def test_proxy_edits_keep_advisory_counts_but_not_path_permissions():
    h = PreviewHistory()
    assert not check(h, 1, "rim", passed=True, contact="sleeve")
    assert not check(h, 1, "rim", contact="sleeve")
    h.geometry_changed()
    assert check(h, 2, "section", x=0.06, contact="rim")
    new, old = h.summary()
    assert not old["current_state"] and old["passed"] == 1
    assert new["current_state"] and new["failed"] == 1 and new["passed"] == 0
    assert "passed_endpoint_bounds" not in new
    notice = new["recurring_obstacle"]
    assert notice["owner_id"] == "O1" and notice["blocked_candidates"] == 2
    assert notice["at_start"] and notice["first_cell"] == 1
    assert "recurring_obstacle" not in old
    notice["by_section"]["finger_tip"] = 50
    h.geometry_changed()
    assert not check(h, 3, "rim")
    third, second, _ = h.summary(limit=None)
    assert second["recurring_obstacle"]["by_section"]["finger_tip"] == 2
    assert third["recurring_obstacle"]["blocked_candidates"] == 3
    h.geometry_changed()
    assert not check(h, 4, "rim", epoch=7)
    assert all("recurring_obstacle" not in row for row in h.summary())


def test_first_appearance_of_a_new_section_is_not_a_recurrence():
    h = PreviewHistory()
    assert not check(h, 1, "rim")
    h.geometry_changed()
    assert not check(h, 2, "section", section="palm")
    h.geometry_changed()
    assert check(h, 3, "rim", section="palm")
    notice = h.summary()[0]["recurring_obstacle"]
    assert notice["by_section"] == {"finger_tip": 1, "palm": 2}


@pytest.mark.parametrize(
    "changes",
    [
        {"epoch": 6},
        {"epoch": None},
        {"owners": {}},
        {"owners": {"section": "O8"}},
        {"stage": "release"},
        {"arm": "left"},
        {"body": "payload"},
        {"z": 0.78},
        {"purpose": "place"},
        {"target": "other"},
        {"milestone_id": 3},
        {"skill": "home"},
        {"progress": 0.4},
        {"segment": None},
    ],
)
def test_no_new_notice_on_unbound_or_different_attempt(changes):
    h = PreviewHistory()
    assert not check(h, 1, "rim")
    h.geometry_changed()
    assert not check(h, 2, "section", **changes)
    assert "recurring_obstacle" not in h.summary()[0]


def test_renaming_during_one_cell_is_not_an_extra_reminder():
    h = PreviewHistory()
    assert not check(h, 1, "rim")
    h.geometry_changed()
    assert not check(h, 1, "section")
    h.geometry_changed()
    assert check(h, 2, "section")
    assert h.summary()[0]["recurring_obstacle"]["blocked_candidates"] == 3


def test_unrelated_parallel_corridor_or_contact_allowance_stays_independent():
    h = PreviewHistory()
    assert not check(h, 1, "rim", progress=0.3, contact="rim")
    h.geometry_changed()
    assert not check(h, 2, "section", x=0.08, progress=0.4, contact="section")
    assert not check(h, 2, "section", progress=0.3, contact="sleeve")
    assert check(h, 3, "section", x=0.015, progress=0.4, contact="section")
    notice = h.summary()[0]["recurring_obstacle"]
    assert not notice["at_start"] and notice["blocked_candidates"] == 2


def test_no_geometry_change_preserves_existing_exact_once_behavior():
    h = PreviewHistory()
    assert not check(h, 1, "rim")
    assert check(h, 2, "rim")
    assert not check(h, 3, "rim")
    (row,) = h.summary()
    assert "recurring_obstacle" not in row
    assert row["failed"] == 3
