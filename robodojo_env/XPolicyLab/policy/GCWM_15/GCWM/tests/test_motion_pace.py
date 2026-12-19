"""Optional free-space timing must not alter requested moves or their checks."""

from copy import deepcopy

import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import motion_pace, robodojo_kinematics as kin, robodojo_tools as tools
from GCWM.preview_search import PreviewSearch
from .test_transport_preview import _plan, station  # noqa: F401


def setup_move(station, side):
    robot, host, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    assert robot.move_to([-.24 if side == "left" else .24, -.12, .92],
                         arm=side, pitch=90, yaw=0, roll=0).reached
    cmd = {a: dict(hold=True) for a in kin.ARMS}
    cmd[side] = dict(xyz=[-.20 if side == "left" else .20, -.22, .91],
                     pitch=90, yaw=60, roll=0, path="line", speed=.35)
    return robot, cmd


@pytest.mark.parametrize("side", ("left", "right"))
def test_free_pace_is_opt_in_and_same_in_preview_and_execution(station, side):
    robot, cmd = setup_move(station, side)
    original = deepcopy(cmd)
    slow = robot.preview_both(**cmd)
    assert cmd == original and slow["predicted_reached"]
    assert slow["pace_option"]["phase"] == "free"
    automatic = deepcopy(cmd)
    automatic[side]["speed"] = "auto"
    fast = robot.preview_both(**automatic)
    assert fast["pace"][side]["speed"] == 1
    assert fast["paired_targets"] == slow["pace_option"]["paired_targets"]
    assert fast["final_joints"] == slow["final_joints"]
    assert slow["paired_targets"] - fast["paired_targets"] == slow["pace_option"]["saved_targets"]
    route = robot.preview_routes([[cmd]])["routes"][0]
    assert route["pace_option"]["segment"] == "segment 0"
    executed = robot.move_both(**automatic)
    assert executed.reached and executed.steps_used == fast["paired_targets"]


def test_numeric_slow_motion_is_not_replaced(station):
    robot, cmd = setup_move(station, "right")
    check = robot.preview_both(**cmd)
    assert check["pace_option"]["saved_targets"] > 0
    assert robot.move_to(arm="right", **cmd["right"]).steps_used == check["paired_targets"]


def test_auto_single_arm_timing_matches_the_offered_path(station):
    robot, cmd = setup_move(station, "left")
    targets = robot.preview_both(**cmd)["pace_option"]["paired_targets"]
    cmd["left"]["speed"] = "auto"
    moved = robot.move_to(arm="left", **cmd["left"])
    assert moved.reached and moved.steps_used == targets


def test_auto_preserves_collision_checks_and_paired_timing(station):
    robot, cmd = setup_move(station, "left")
    cmd["left"]["speed"] = "auto"
    cmd["right"] = dict(xyz=[.24, -.13, .91], speed="auto")
    result = robot.preview_both(**cmd)
    assert result["predicted_reached"] and "pace_option" not in result
    assert all(v["phase"] == "guarded" for v in result["pace"].values())
    robot.protect("bound", cmd["left"]["xyz"], [.09]*3)
    assert not robot.preview_both(**cmd)["feasible"]
    before = station[2].step_count
    assert not robot.move_both(**cmd).reached and station[2].step_count == before


def test_pace_classifies_contact_load_and_grip(station):
    setup_move(station, "left")
    q = station[2].joints["left"]
    def phase(**changes):
        params = dict(scene={}, contact=None, coupled=False, loads=set(), spec={},
                      opening=1., command=1.)
        params.update(changes)
        return motion_pace.phase("left", q, [q], **params)[0]
    assert phase(contact={"arm":"left"}) == "contact"
    assert phase(spec={"grasp":{"width_mm":20}}) == "contact"
    assert phase(uncertain=True) == phase(coupled=True) == phase(command=.5) == "guarded"
    assert phase(loads={"left"}) == "guarded"
    box = dict(size=[.05]*3, offset=[0]*3, margin=.001)
    carrying = dict(loads={"left"}, opening=.4, command=0, scene={"payloads":{"left":box}})
    assert phase(**carrying) == "carry"
    box["offset"] = [.0, .02, .0]
    assert phase(**carrying) == "guarded"
    box["offset"] = [0.]*3
    box["size"] = [.4]*3
    assert phase(**carrying) == "guarded"


def test_advice_dropped_if_faster_sweep_fails(station, monkeypatch):
    robot, cmd = setup_move(station, "right")
    slow = robot.preview_both(**cmd)
    original = tools._checked_segment
    def check(*a):
        route, issue = original(*a)
        if len(route) < slow["paired_targets"]:
            return route, ("alternate failed", "")
        return route, issue
    monkeypatch.setattr(tools, "_checked_segment", check)
    out = robot.preview_both(**cmd)
    assert out["predicted_reached"] and "pace_option" not in out


def test_no_faster_segment_suggested_when_a_later_stage_fails(station):
    robot, cmd = setup_move(station, "right")
    bad = deepcopy(cmd)
    bad["right"]["xyz"] = [1.1, -.2, .95]
    route = robot.preview_routes([[cmd, bad]])["routes"][0]
    assert route["failed_segment"] == 1 and "pace_option" not in route
    plan = _plan(robot)
    plan["approach"].insert(0, cmd)
    assert "pace_option" in robot.preview_transport(**plan)
    plan["carry"].append(bad)
    failed = robot.preview_transport(**plan)
    assert failed["failed_stage"] == "carry" and "pace_option" not in failed


def test_timing_and_exchange_visible_in_pure_feedback(station, tmp_path):
    robot, cmd = setup_move(station, "left")
    cells = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    result = cells.execute_tool("python", {"code":f"p=robo.preview_both(**{cmd!r})"}).result
    assert result["pace_option"]["phase"] == "free", result
    assert "speed='auto'" in result["pace_option"]["use"]
    search = PreviewSearch()
    search.note_pace({"pace_option":result["pace_option"], "feasible":True}, "preview 1")
    search.geometry_changed()
    assert search.pace_option is None
    plan = _plan(robot, "right")
    plan.pop("next_approach")
    plan["approach"][0]["right"]["speed"] = .35
    result = cells.execute_tool("python", {"code":f"p=robo.preview_transport(**{plan!r})"}).result
    assert "robo.transfer" in result["handoff_hint"], result
