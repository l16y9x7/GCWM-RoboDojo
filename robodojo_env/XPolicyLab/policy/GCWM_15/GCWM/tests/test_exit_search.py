"""A rejected retreat may have a shorter alternative, never an implicit action."""
import ast
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.openai_runtime import _tool_result_text
from GCWM.preview_search import PreviewSearch
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot, _Withdrawal

from .test_preview_search import PreviewBackend
from .test_robodojo_colour import paired_insert, world  # noqa: F401
from .test_withdrawal import _stage


def station(arm="right", *, clearance=.0):
    backend = PreviewBackend()
    robot = RobodojoOfficialColourRobot(backend)
    rotation = kin.orientation(48, 25, -12)
    start = np.array([.11, .01, .96])
    wrist = SimpleNamespace(tcp_pos=start, eef_quat=kin.quat_wxyz(rotation), gripper=.45)
    robot._latest_state = lambda: SimpleNamespace(arm=lambda name: wrist, truncated=False, step=backend.env_steps())
    robot._withdrawals[arm] = _Withdrawal(wrist, near_face=-clearance)
    robot._precision_release_arms.add(arm)
    other = "left" if arm == "right" else "right"
    request = {arm: dict(xyz=(start - .08 * rotation[:, 0]).tolist(), speed=.25, path="line",
                         position_tol_mm=1.3, angle_tol_deg=.6),
               other: {"hold": True}, "contact": dict(arm=arm, obstacle="body", body="gripper", start=0)}
    tested = []

    def preview(route):
        tested.append(deepcopy(route))
        delta = rotation.T @ (route[0][arm]["xyz"] - start)
        # Only a shorter path with lateral clearance is reachable.
        ok = -.06 < delta[0] < -.01 and delta[2] > .003
        return dict(feasible=bool(ok), predicted_reached=bool(ok), reason=None if ok else "blocked")

    backend.preview = preview
    return robot, request, tested


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("single", [True, False])
def test_short_exit_is_a_separate_checked_option(arm, single):
    robot, original, tested = station(arm, clearance=.007)
    before = deepcopy(original)
    if single:
        row = robot.preview_both(**original)
    else:
        plan = robot.preview_routes([[original]])
        assert plan["selected_index"] is plan["next_move"] is None
        row, = plan["routes"]
    assert not row["feasible"] and row["reason"].startswith("blocked")
    option = row["withdrawal_option"]
    assert original == before and option["contact"] == original["contact"]
    assert option[arm]["position_tol_mm"] == 1.3 and option[arm]["angle_tol_deg"] == .6
    assert option[arm]["speed"] == .25 and option[arm]["gripper"] == robot.KEEP
    assert option[arm]["path"] == "line" and [option] in tested
    assert robot._withdrawals[arm].previous is None
    assert robot._withdrawals[arm].advance(option[arm]).cleared()
    assert robot.preview_both(**option)["feasible"]
    assert not robot._backend.moves


def test_exit_search_shares_limits_and_reports_in_python(tmp_path):
    robot, segment, tested = station()
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    result = tools.execute_tool("python", {"code": f"""
route = [{segment!r}]
answer = robo.preview_routes([route])
print(answer["routes"])
robo.preview_routes([route])
"""}).result
    assert "withdrawal_option" in result["stdout"]
    assert result["withdrawal_recommendation"]["call"] == (
        "robo.move_both(**answer['routes'][0]['withdrawal_option'])")
    assert len(tested) == 7  # Two user previews and a single five-candidate search.
    assert not robot._backend.moves
    search = robot._ledger.preview_search = PreviewSearch()
    assert robot.preview_both(**segment)["withdrawal_option"]
    assert search.checked == 6
    search.geometry_changed()
    search.checked = search.MAX_CANDIDATES - 1
    row = robot.preview_both(**segment)
    assert not row["feasible"] and "withdrawal_option" not in row
    assert search.checked == search.MAX_CANDIDATES and search.stopped is None


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("single", [True, False])
def test_unprinted_preview_recommends_only_the_checked_exit(tmp_path, arm, single):
    robot, segment, tested = station(arm)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    preview = "robo.preview_both(**route)" if single else "robo.preview_routes([[route]])"
    row = "q" if single else "q['routes'][0]"
    reply = tools.execute_tool("python", {"code": f"""
route = {segment!r}
q = {preview}
assert not {row}['feasible'] and not q.get('next_move') and q.get('selected_index') is None
{row}['withdrawal_option']['{arm}']['xyz'][0] += .5
"""})
    assert not reply.result["stdout"] and "value" not in reply.result
    assert "withdrawal_recommendation" in _tool_result_text(reply)
    advice = reply.result["withdrawal_recommendation"]
    assert arm in advice["next"] and "separation" in advice["after"] and "opening" in advice["after"]
    assert advice["call"].startswith("robo.move_both(**")
    option = ast.literal_eval(advice["call"][len("robo.move_both(**"):-1])
    assert [option] in tested and option[arm]["path"] == "line" and option[arm]["gripper"] == robot.KEEP
    assert not robot._backend.moves
    assert "withdrawal_recommendation" not in tools.execute_tool("python", {"code": "pass"}).result


@pytest.mark.parametrize("expression, alias", [
    ("q = robo.preview_both(**route)\nq", "q['withdrawal_option']"),
    ("q = robo.preview_routes([[route]])\nprint(q['routes'])", "q['routes'][0]['withdrawal_option']"),
    ("rows = robo.preview_routes([[route]])['routes']\nrows", "rows[0]['withdrawal_option']"),
    ("exit_move = robo.preview_both(**route)['withdrawal_option']\nprint(exit_move)", "exit_move"),
    ("print(robo.preview_both(**route))", None),
    ("q = robo.preview_both(**route)\nprint(q)\nq['withdrawal_option']['right']['xyz'][0] += .5", None),
])
def test_printed_recommendation_uses_only_live_unmodified_bindings(tmp_path, expression, alias):
    robot, segment, tested = station()
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    reply = tools.execute_tool("python", {"code": f"route = {segment!r}\n{expression}"}).result
    advice = reply["withdrawal_recommendation"]
    assert reply.get("value") or reply["stdout"]
    if alias:
        assert advice["call"] == f"robo.move_both(**{alias})"
    else:
        assert advice["call"].startswith("robo.move_both(**{")
    assert not robot._backend.moves
    done = tools.execute_tool("python", {"code": advice["call"]}).result
    assert not (done.keys() & {"motion_pause", "exception", "withdrawal_recommendation"}), done
    move, = robot._backend.moves
    assert {key: move[key] for key in ("left", "right", "contact")} == tested[2][0]


@pytest.mark.parametrize("change", [
    "robo.move_both(**q['withdrawal_option'])",
    "robo.wait(1)",  # Even a backend with a stationary step counter consumes the recommendation.
    "robo.protect('nearby', [.1, 0, 1.], [.02, .02, .02])",
    "robo.held_tip('right', clear=True)",
])
def test_exit_recommendation_expires_in_same_cell(tmp_path, change):
    robot, segment, _ = station()
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    reply = tools.execute_tool("python", {"code": f"""
q = robo.preview_both(**{segment!r})
assert 'withdrawal_option' in q
{change}
"""}).result
    assert not (reply.keys() & {"exception", "motion_pause", "withdrawal_recommendation"}), reply


def test_explicit_success_supersedes_short_exit_in_same_cell(tmp_path):
    robot, segment, _ = station()
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    reply = tools.execute_tool("python", {"code": f"""
q = robo.preview_both(**{segment!r})
shorter = q['withdrawal_option']
candidate = dict(shorter, right=dict(shorter['right'], speed=.15))
r = robo.preview_routes([[candidate]])
assert r['selected_index'] == 0 and r['next_move']['right']['speed'] == .15
"""}).result
    assert not (reply.keys() & {"exception", "motion_pause", "withdrawal_recommendation"}), reply
    assert not robot._backend.moves


@pytest.mark.parametrize("invalidate", [True, False])
def test_search_stop_never_relabels_an_exit_as_a_submitted_route(tmp_path, invalidate):
    robot, segment, _ = station()
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    reply = tools.execute_tool("python", {"code": f"""
route = {segment!r}
q = robo.preview_both(**route)
if {invalidate}:
    robo.held_tip("right", clear=True)
for _ in range(32):
    robo.preview_both(**route)
"""}).result
    assert "exception" not in reply
    stop = reply["preview_search"]
    assert stop["reason"] == "candidate_limit" and not (stop.keys() & {"feasible_route", "feasible_skill"})
    assert ("withdrawal_recommendation" in reply) is not invalidate
    assert ("withdrawal_recommendation" in stop["next"]) is not invalidate
    assert not robot._backend.moves


@pytest.mark.parametrize("change", ["loaded", "joint", "turn", "short", "other", "forward", "corridor",
                                    "late_contact", "new_grasp"])
def test_exit_search_ignores_unrelated_or_unverified_routes(change):
    robot, pair, tested = station()
    exit_check = robot._withdrawals["right"]
    spec = pair["right"]
    if change == "loaded":
        exit_check.near_face = None
    elif change == "joint":
        spec["path"] = "joint"
    elif change == "turn":
        spec["roll"] = 90
    elif change == "short":
        spec["xyz"] = exit_check.origin.tcp_pos - .008 * kin.rot_from_quat(exit_check.origin.eef_quat)[:, 0]
    elif change == "other":
        pair["left"] = dict(xyz=[.2, 0, .90])
    elif change == "late_contact":
        pair["contact"]["start"] = .9
    elif change == "forward":
        spec["xyz"] = 2 * exit_check.origin.tcp_pos - spec["xyz"]
    elif change == "corridor":
        robot._insert_corridors["right"] = SimpleNamespace(advances=lambda *args: True)
    else:
        spec["grasp"] = dict(contacts=[[0, 0, .9], [.02, 0, .9]], width_mm=20, error_mm=1)
    row = robot.preview_both(**pair)
    assert "withdrawal_option" not in row and len(tested) == 1


def test_exit_search_preserves_successful_choices_and_later_failures():
    robot, pair, tested = station()
    option = robot.preview_both(**pair)["withdrawal_option"]
    tested.clear()
    result = robot.preview_routes([[pair], [option]])
    assert result["selected_index"] == 1 and result["next_move"] == option
    assert len(tested) == 2 and not any("withdrawal_option" in r for r in result["routes"])
    robot._backend.preview = lambda _: dict(feasible=False, failed_segment=1, reason="second")
    row = robot.preview_routes([[pair, pair]])["routes"][0]
    assert row["reason"] == "second" and "withdrawal_option" not in row


def test_short_exit_can_be_executed_after_partial_open(paired_insert):
    robot, _, scene, *_ = paired_insert
    long = _stage(paired_insert, travel=.65)
    steps = scene.step_count
    auto = dict(long, right={**long["right"], "path": "auto"})
    failed = robot.preview_both(**auto)
    assert not failed["feasible"] and "withdrawal" in failed["reason"]
    assert "Supply grasp" not in failed["reason"]
    preview = robot.preview_routes([[long]])
    assert preview["next_move"] is None and scene.step_count == steps
    option = preview["routes"][0]["withdrawal_option"]
    assert robot.move_both(**option).reached
    assert "right" not in robot._release_supports
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_unprinted_recommendation_runs_only_when_explicitly_called(tmp_path, paired_insert):
    robot, _, scene, *_ = paired_insert
    long = _stage(paired_insert, travel=.65)
    long["right"]["xyz"] = long["right"]["xyz"].tolist()
    before = scene.step_count
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    reply = tools.execute_tool("python", {"code": f"q = robo.preview_routes([[{long!r}]])"}).result
    assert scene.step_count == before and "right" in robot._release_supports
    command = reply["withdrawal_recommendation"]["call"]
    done = tools.execute_tool("python", {"code": command}).result
    assert not (done.keys() & {"motion_pause", "exception", "withdrawal_recommendation"}), done
    assert scene.step_count > before and "right" not in robot._release_supports
    assert robot._latest_state().arm("right").gripper < 1
