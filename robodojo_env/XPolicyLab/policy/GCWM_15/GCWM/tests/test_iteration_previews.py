"""The live journal reflects the RGB guard verdict for each actual candidate."""

import json
from types import SimpleNamespace

import pytest

from GCWM._backend import ToolError
from GCWM.iteration import IterationAudit
from .test_flat_release import placement  # noqa: F401
from .test_insertion_preview import _pose, _register, world  # noqa: F401
from .test_release_preview import _open
from .test_transport_preview import _sized_pick, station  # noqa: F401


def _enable(robot, folder):
    ledger = robot._ledger
    ledger.set_context(cell=7)
    ledger.audit = IterationAudit(folder)
    return ledger


def _rows(ledger):
    return [json.loads(line) for line in ledger.audit.path.read_text("utf8").splitlines()]


def _check(ledger, row, expected):
    assert row["kind"] == "preview" and row["cell"] == 7
    if row["call_index"] is not None:
        assert ledger.records[row["call_index"]].tool == row["tool"]
    assert len(row["candidates"]) == len(expected)
    for logged, actual in zip(row["candidates"], expected, strict=True):
        for key in ("feasible", "predicted_reached", "reason", "failed_stage", "failed_segment",
                    "release_ready", "insert_ready", "collision"):
            assert logged.get(key) == actual.get(key)


@pytest.mark.parametrize("arm,other", [("left", "right"), ("right", "left")])
def test_current_close_preview_requires_same_evidence_as_motion(station, tmp_path, arm, other, monkeypatch):
    from copy import deepcopy
    from GCWM._backend import GraspEvidenceRequired

    robot, _, env = station
    ledger = _enable(robot, tmp_path)
    close = {arm: dict(gripper=robot.CLOSE), other: dict(hold=True)}
    opening = {arm: dict(gripper=robot.OPEN), other: dict(hold=True)}
    assert robot.preview_both(**close)["predicted_reached"]
    robot.grasp_check(arm)
    original = deepcopy(robot._grasp_checks)
    blocked = robot.preview_both(**close)
    candidates = robot.preview_routes([[close], [opening]])
    assert not blocked["feasible"] and "pads" in blocked["reason"]
    assert candidates["selected_index"] == 1 and candidates["next_move"] == opening
    _check(ledger, _rows(ledger)[-1], candidates["routes"])
    assert robot._grasp_checks == original and not env.step_count and not ledger.motion_pause
    with pytest.raises(GraspEvidenceRequired):
        robot.move_both(**close)
    assert not env.step_count
    ledger.set_context(cell=8)
    monkeypatch.setattr(robot, "_shown_camera", lambda *args: None)
    robot.grasp_check(arm, step=0, camera="cam_head", aligned=True,
                      pads=("first flank", "second flank"), depth="both pads straddle the feature")
    assert robot.preview_both(**close)["predicted_reached"]
    assert robot.preview_routes([[close]])["selected_index"] == 0
    assert not env.step_count
    robot.move_both(**close)
    assert env.step_count > 0


def test_partial_release_previews_ask_for_support_instead_of_another_grasp(station):
    from GCWM.robodojo_xpl_rgb import _PrecisionGrasp
    from .test_scene_memory import close, call

    robot, _, env = station
    ledger = robot._ledger
    ledger.memory.declare(["part"])
    ledger.memory.sync_plan(dict(next_id=1, milestones=[dict(id=1, status="active", target="place", refs=["O1"])]))
    close(ledger, mid=1, name="O1")
    call(ledger, "grip", dict(arm="right", gripper=-1),
         dict(step=2, arms=dict(right=dict(opening=.782))), n=2)
    assert ledger.memory.release_in_progress("right")
    robot._grasp_checks["right"] = _PrecisionGrasp(opening_target=.782)
    pair = dict(left=dict(hold=True), right=dict(xyz=[.24, -.14, .9], pitch=90, yaw=0))
    reply = robot.preview_both(**pair)
    assert not reply["feasible"] and "partially open" in reply["reason"]
    call(ledger, "grip", dict(arm="right", gripper=-1), dict(step=3, arms=dict(right=dict(opening=1.))), n=3)
    assert not ledger.memory.release_in_progress("right")
    assert "Supply grasp" in robot.preview_both(**pair)["reason"]
    assert env.step_count == 0


def test_release_refusal_overrides_passed_geometry_before_journaling(placement, tmp_path):
    robot, env, _ = placement
    ledger = _enable(robot, tmp_path)
    robot.contact_check("right", "release")
    move = _open(robot)
    direct = robot.preview_both(**move)
    routes = robot.preview_routes([[move]])
    assert direct["geometry_feasible"] and not direct["release_ready"]
    assert routes["selected_index"] is None
    one, two = _rows(ledger)
    assert one["call_index"] < two["call_index"]
    _check(ledger, one, [direct])
    _check(ledger, two, routes["routes"])
    assert not env.step_count and not ledger.motion_pause


def test_insert_candidate_order_and_following_dispatch(world, tmp_path):
    robot, env, tcp, _ = _register(world, tmp_path)
    ledger = _enable(robot, tmp_path)
    before = env.step_count
    inward, retreat = _pose(tcp - [0, 0, .018]), _pose(tcp + [0, 0, .016])
    result = robot.preview_routes([[inward], [retreat]])
    assert result["selected_index"] == 1 and not result["routes"][0]["insert_ready"]
    assert env.step_count == before
    assert robot.move_both(**result["next_move"]).reached
    preview, check = _rows(ledger)
    _check(ledger, preview, result["routes"])
    assert check["kind"] == "check" and check["call_index"] > preview["call_index"]


def test_transport_reports_corrected_approach_index(station, tmp_path):
    robot, _, env = station
    plan = _sized_pick(robot)
    ledger = _enable(robot, tmp_path)
    robot._insert_corridors["right"] = SimpleNamespace(
        advances=lambda wrist, spec: spec["xyz"][2] < wrist.tcp_pos[2] and spec["xyz"][2] < .8)
    result = robot.preview_transport(**plan)
    assert not result["insert_ready"] and result["failed_stage"] == "approach"
    assert result["failed_segment"] == 1
    row, = _rows(ledger)
    _check(ledger, row, [result])
    assert not env.step_count


def test_local_skill_refusals_do_not_borrow_previous_host_call(station, tmp_path):
    robot, _, env = station
    ledger = _enable(robot, tmp_path)
    home = robot.preview_home()
    insert = robot.insert([.25, 0., .9], [0, 0, -1], .01, paired_views={"a": {}}, preview=True)
    robot._handoff_contact = ("left", -1, None, False)
    transfer = robot.transfer("left", "release", preview=True)
    first, second, third = _rows(ledger)
    _check(ledger, first, [home])
    assert first["call_index"] is not None
    for row, tool, result in [(second, "preview_insert", insert), (third, "preview_transfer", transfer)]:
        assert row["call_index"] is None and row["tool"] == tool
        assert not result["feasible"] and result["reason"]
        _check(ledger, row, [result])
    assert not env.step_count and not ledger.motion_pause


def test_rejected_host_request_is_logged_once_and_still_raises(station, tmp_path):
    robot, _, env = station
    plan = _sized_pick(robot)
    ledger = _enable(robot, tmp_path)
    plan["name"] = "missing"
    with pytest.raises(ToolError) as exc:
        robot.preview_transport(**plan)
    row, = _rows(ledger)
    _check(ledger, row, [dict(feasible=False, predicted_reached=False, reason=str(exc.value))])
    assert row["tool"] == "preview_transport" and row["call_index"] is not None
    assert not env.step_count
