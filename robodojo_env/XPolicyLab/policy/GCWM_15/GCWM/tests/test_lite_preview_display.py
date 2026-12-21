"""Preview projections share diagnoses without turning alternatives into actions."""
from copy import deepcopy

from GCWM.lite_preview_display import group_previews, project_preview


def _route(mm=-3.849, arm="right"):
    reason = (f"planned step 1: {arm} gripper may intersect 'panel' "
              f"(padded clearance_mm={mm:.2f}, path_progress=0.0000) Verify contact first.")
    collision = dict(arm=arm, body="gripper", obstacle="panel", clearance_mm=mm,
                     path_progress=0.0, sweep_margin_mm=mm + 4.0,
                     contact_candidate=dict(arm=arm, body="gripper", obstacle="panel", start=0.0),
                     contact_note="Confirm initial contact before repeating.")
    return dict(feasible=False, predicted_reached=False, approximate=False, paired_targets=0,
                reason=reason, failed_segment=0, collision=collision)


def _transport(n, arm="right"):
    return dict(_route(arm=arm), geometry_only=True, grasp_verified=False, support_verified=False,
                paired_targets=n, stages=[dict(stage="approach", paired_targets=n - 1),
                                          dict(stage="close", paired_targets=1)], failed_stage="carry")


def test_route_indices_and_collision_differences_stay_exact():
    routes = [_route(v) for v in (-3.849, -3.819, -3.812, -3.564)]
    routes[1]["release_ready"] = False
    raw = dict(routes=routes, selected_index=None, next_move=None)
    original = deepcopy(raw)
    view = project_preview(raw)
    assert raw == original and len(repr(view)) < len(repr(raw)) * .6
    assert view["selected_index"] is view["next_move"] is None
    common = view["common_to_routes"]
    assert common["feasible"] is False
    assert isinstance(view["routes"], list)
    for segment, reason in [(r.get("failed_segment"), r.get("reason")) for r in view["routes"]]:
        assert segment == 0
        assert "padded clearance" in reason and "Verify contact" in reason
    for i, route in enumerate(routes):
        delta = view["routes"][i]
        assert {**common["collision"], **delta["collision"]} == route["collision"]
        assert ("release_ready" in delta) == (i == 1)


def test_different_types_and_stale_rounded_echo_are_not_conflated():
    routes = [_route(), _route()]
    routes[0]["collision"]["clearance_mm"] = -4.0
    routes[0]["warning"] = False
    routes[1]["warning"] = 0
    view = project_preview(dict(routes=routes, selected_index=None, next_move=None))
    by_index = view["routes"]
    assert "clearance_mm=-3.85" in by_index[0]["reason"]
    assert by_index[0]["collision"]["clearance_mm"] == -4.0
    assert by_index[0]["warning"] is False and type(by_index[1]["warning"]) is int


def test_selected_or_incomplete_results_are_not_grouped():
    success = dict(_route(), feasible=True, predicted_reached=True)
    selected = dict(routes=[_route(), success], selected_index=1, next_move=dict(left="KEEP"))
    executed = dict(selected_index=0, next_move=None, checked=1, failure=None, motion=dict(blocked=True))
    for item in (selected, executed, dict(routes=[_route()]), dict(groups=[None], index=1, reason="x")):
        assert project_preview(item) is item
    assert group_previews([("", _transport(3)), ("", selected)]) is None
    assert group_previews([("", _transport(3)), ("", dict(_transport(4), feasible=True))]) is None


def test_grasp_echo_requires_same_arm_and_obstacle_and_exact_dimension():
    raw = _transport(5)
    raw["collision"].update(hand_section="finger_tip", hand_section_width_mm=13.21)
    raw["grasp_constraints"] = dict(arm="right", obstacle="panel", hand_section="finger_tip",
                                     hand_section_width_mm=13.22, entry_gap_mm=39)
    assert project_preview(raw)["grasp_constraints"] == dict(hand_section_width_mm=13.22, entry_gap_mm=39)
    raw["grasp_constraints"]["arm"] = "left"
    assert project_preview(raw)["grasp_constraints"] == raw["grasp_constraints"]


def test_transport_calls_remain_independent_and_in_order():
    rows = [(f"{arm} {i} ", _transport(i, arm)) for arm in ("left", "right") for i in range(5, 9)]
    original = deepcopy(rows)
    view = group_previews(rows)
    assert rows == original and len(repr(view)) < len(repr(rows)) * .6
    assert len(view["runs"]) == 2
    for arm, run in zip(("left", "right"), view["runs"]):
        assert run["common"]["collision"]["arm"] == arm
        assert run["common"]["failed_stage"] == "carry"
        assert run["common"]["support_verified"] is False
        for i, call in enumerate(run["per_call"], 5):
            assert call["label"] == f"{arm} {i}"
            assert call["stages"] == _transport(i)["stages"]


def test_detailed_stages_and_prefixed_single_route_calls_are_preserved():
    row = _transport(7)
    row["stages"][0]["warning"] = "uncertain"
    assert project_preview(row)["stages"] == row["stages"]
    rows = [("0.78 15 ", dict(routes=[_route()], selected_index=None, next_move=None))] * 3
    view = group_previews(rows)
    assert view["common"]["routes[0]"]["failed_segment"] == 0
    assert view["common"]["label"] == "0.78 15"
    assert len(view["per_call"]) == 3


def test_solver_group_example_is_not_the_last_failure():
    common = dict(failed_stage="carry", failed_segment=1)
    groups = [dict(common, indices=[0, 3], reason="unreachable",
                   example=dict(index=0, reason="8 mm and 9 deg away")),
              dict(common, indices=[2], reason="14 mm > 10 mm")]
    failure = dict(common, index=3, reason="9 mm and 11 deg away", groups=groups,
                   summary=dict(checked=3, passed=0))
    raw = dict(selected_index=None, next_move=None, motion=None, checked=3, skipped={"duplicate": 1},
               failure=failure, stop="preview_budget", untested_from=4, ik_advice=dict(arm="left"))
    original = deepcopy(raw)
    projected = project_preview(raw)
    assert raw == original
    assert projected == dict(raw, failure=project_preview(failure))
    detail = projected["failure"]
    assert detail["reason"] == failure["reason"]
    assert detail["summary"] == failure["summary"]
    assert [dict(detail["common_to_groups"], **g) for g in detail["groups"]] == groups
