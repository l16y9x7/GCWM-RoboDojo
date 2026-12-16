"""Public jaw requests must describe the same geometry in preview and motion."""
# ruff: noqa: F811 -- use the existing offline robot fixtures by name.
from copy import deepcopy

import pytest

from GCWM.gripper import opening_for_gap

from .test_layout_pickup import transfer  # noqa: F401
from .test_preview_search import station as search_cell  # noqa: F401
from .test_transport_preview import _sized_pick, station  # noqa: F401


def _named_plan(legacy):
    plan = deepcopy(legacy)
    plan["held_span_mm"] = plan.pop("gap_mm")
    pre = plan["approach"][0][plan["arm"]]
    pre["entry_gap_mm"] = pre.pop("gap_mm")
    return plan


@pytest.mark.parametrize("arm", ["left", "right"])
def test_transport_aliases_reuse_exact_entry_across_spellings(station, arm):
    robot, _, env = station
    old = _sized_pick(robot, arm)
    new = _named_plan(old)
    checked, executed = (old, new) if arm == "left" else (new, old)
    original = deepcopy(checked)
    report = robot.preview_transport(**checked)
    assert report["predicted_reached"] and report["geometry_only"] and not env.step_count
    assert checked == original
    pre, entry = executed["approach"]
    if arm == "left":
        first = robot.move_to(arm=arm, **pre[arm])
    else:
        first = robot.move_both(**pre)
    assert first.reached and env.step_count > 0
    assert env.grip[arm] == pytest.approx(opening_for_gap(54))
    assert robot.move_both(**entry).reached


def test_held_span_cannot_replace_entry_clearance_or_change_evidence(station):
    robot, _, env = station
    legacy = _sized_pick(robot)
    plan = _named_plan(legacy)
    result = robot.preview_transport(**dict(plan, held_span_mm=51))
    assert result["failed_stage"] == "close" and "held_span_mm" in result["reason"]
    assert robot.preview_transport(**plan) == robot.preview_transport(**legacy)
    pre = plan["approach"][0]
    pre["right"]["entry_gap_mm"] = 53
    assert robot.move_both(**pre).blocked and not env.step_count


@pytest.mark.parametrize("arm", ["left", "right"])
def test_entry_alias_routes_replay_exact_public_next_move(station, arm):
    robot, _, env = station
    old = _sized_pick(robot, arm)["approach"]
    route = deepcopy(old)
    pre = route[0][arm]
    pre["entry_gap_mm"] = pre.pop("gap_mm")
    report = robot.preview_routes([dict(name="entry", segments=route)])
    assert report["selected_index"] == 0 and report["next_move"] == route[0]
    assert report["routes"] == robot.preview_routes([old])["routes"]
    assert not env.step_count and robot.move_both(**report["next_move"]).reached
    assert env.grip[arm] == pytest.approx(opening_for_gap(54))


def test_entry_alias_survives_preview_budget_replay(search_cell):
    cell, backend = search_cell
    reply = cell("""
clear = dict(left=dict(hold=True), right=dict(gripper=robo.OPEN, entry_gap_mm=54))
robo.preview_both(**clear)
for _ in range(13):
    robo.preview_both(**blocked)
""")
    segment, = reply["preview_search"]["feasible_route"]
    assert segment["right"] == dict(gripper=-1, entry_gap_mm=54)
    assert not backend.moves
    cell(f"assert robo.move_both(**{segment!r}).reached")
    assert backend.moves[0]["right"] == dict(gripper=-1, opening=opening_for_gap(54))


def test_layout_aliases_keep_pickup_and_motion_separate(transfer):
    robot, env, steps, pickup = transfer
    data = dict(pickup)
    data["held_span_mm"] = data.pop("gap_mm")
    legacy = robot.preview_layouts("support", steps, [], pickup=pickup)
    assert robot.preview_layouts("support", steps, [], pickup=data) == legacy
    with pytest.raises(ValueError, match="held_span_mm.*gap_mm"):
        robot.preview_layouts("support", steps, [], pickup=dict(data, gap_mm=44))
    steps[0]["right"].update(gripper=robot.OPEN, entry_gap_mm=54)
    with pytest.raises(ValueError, match="Omit gripper"):
        robot.preview_layouts("support", steps, [], pickup=data)
    other = deepcopy(steps)
    pose = other[0]["right"]
    pose["gap_mm"] = pose.pop("entry_gap_mm")
    actual = robot.preview_layouts("support", steps, [])
    assert actual == robot.preview_layouts("support", other, [])
    assert not env.step_count


@pytest.mark.parametrize("value", [True, 0, -1, 88.1, float("nan")])
def test_gap_aliases_reject_invalid_mm_before_preview_or_motion(station, value):
    robot, _, env = station
    plan = _named_plan(_sized_pick(robot))
    with pytest.raises(ValueError, match="held_span_mm"):
        robot.preview_transport(**dict(plan, held_span_mm=value))
    pose = dict(plan["approach"][0]["right"], entry_gap_mm=value)
    with pytest.raises(ValueError, match="entry_gap_mm"):
        robot.move_to(**pose)
    with pytest.raises(ValueError, match="entry_gap_mm"):
        robot.preview_both(left=dict(hold=True), right=pose)
    assert not env.step_count and not robot._ledger.preview_search.checked


def test_conflicting_jaw_requests_never_dispatch(station):
    robot, _, env = station
    plan = _named_plan(_sized_pick(robot))
    with pytest.raises(ValueError, match="held_span_mm.*gap_mm"):
        robot.preview_transport(**dict(plan, gap_mm=40))
    del plan["held_span_mm"]
    with pytest.raises(ValueError, match="held_span_mm"):
        robot.preview_transport(**plan)
    pre = plan["approach"][0]
    pre["right"]["gap_mm"] = 44
    with pytest.raises(ValueError, match="entry_gap_mm.*gap_mm"):
        robot.move_both(**pre)
    with pytest.raises(ValueError, match="entry_gap_mm.*gap_mm"):
        robot.preview_routes([plan["approach"]])
    with pytest.raises(ValueError, match="entry_gap_mm.*gap_mm"):
        robot.preview_transport(**dict(plan, held_span_mm=40))
    del pre["right"]["gap_mm"]
    alternatives = (dict(gripper=robot.CLOSE), dict(gripper=robot.KEEP), dict(opening=.5))
    for cell, other in enumerate(alternatives, start=3):
        robot._ledger.set_context(cell=cell)  # Each failed motion pauses its own cell.
        with pytest.raises(ValueError):
            robot.move_to(**{**pre["right"], **other})
        assert robot._ledger.motion_pause and not env.step_count
    assert not robot._ledger.preview_search.checked
