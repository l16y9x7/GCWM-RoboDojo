"""A precise motion or a contact mark alone is not evidence of load transfer."""

import ast
from unittest.mock import patch

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired
from GCWM.arms import ArmToolkit
from GCWM.feedback import compact_display, compact_feedback_output

from .test_flat_release import placement  # noqa: F401
from .test_insertion_preview import _pose, _register
from .test_robodojo_colour import _witness_insert, world  # noqa: F401


def _stroke(entry, depth=.012):
    return dict(target=entry, depth=depth, direction=[0, 0, -1], tip_offset=[0, 0, -.01])


@pytest.mark.parametrize("preview", [True, False])
def test_insert_plan_change_reports_new_depth_and_recovers(world, tmp_path, preview):
    robot, scene, _, entry = _register(world, tmp_path)
    robot._lite_mode = True
    start = scene.step_count
    _witness_insert(robot, {"edge": entry})
    new = _stroke(entry, .009)
    if preview:
        result = robot.insert(**new, preview=True)
        assert not result["feasible"] and result["geometry_feasible"]
        assert "depth 12 to 9 mm" in result["reason"]
    with pytest.raises(ContactEvidenceRequired, match="depth 12 to 9 mm.*contact_check.*same arguments"):
        robot.insert(**new)
    assert scene.step_count == start
    _witness_insert(robot, {"edge": entry})
    assert robot.insert(**new, preview=True)["feasible"]
    assert robot.insert(**new)["reached"]


@pytest.mark.parametrize("ordinary", [False, True])
def test_contact_after_advance_is_not_stable_seating(world, tmp_path, ordinary):
    robot, _, tcp, entry = _register(world, tmp_path)
    robot._lite_mode = True
    _witness_insert(robot, {"edge": entry})
    if ordinary:
        assert robot.move_both(**_pose(tcp - [0, 0, .018])).reached
    else:
        assert robot.insert(**_stroke(entry))["reached"]
    step = robot.state().step
    robot._backend.toolkit.state.on_delivery([dict(step=step, images={"cam_head": None})])()
    result = robot.contact_check("right", "release", step=step, camera="cam_head",
                                 edges={"edge": robot.project(entry)})
    assert result["status"] == "ready" and result["seat"]["status"] == "uncertain"
    assert result["seat"]["min_tip_depth_mm"] == pytest.approx(8 if ordinary else 12, abs=2)
    assert robot._ledger.records[-1].summary["seat"] == result["seat"]


def test_flat_support_has_no_seat_probe(placement):
    robot, _, marks = placement
    robot._lite_mode = True
    assert "seat" not in robot.contact_check("right", "release", **marks())


@pytest.mark.parametrize("printed", [True, False])
def test_compact_feedback_keeps_unresolved_seat(placement, tmp_path, printed):
    robot, _, marks = placement
    robot._lite_mode = True
    args = marks()
    edge = args["edges"]["near"].tolist()
    robot.contact_check("right", "insert", step=robot.state().step, camera="cam_head", edges=dict(edge=edge))
    call = f"robo.contact_check('right', 'release', step={args['step']}, camera='cam_head', edges={{'edge':{edge}}})"
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")
    reply = tools.execute_tool("python", {"code": f"print({call})" if printed else call}).result
    output = compact_feedback_output(reply)["stdout" if printed else "value"]
    result = ast.literal_eval(compact_display(output))
    assert result["status"] == "ready" and result["seat"]["status"] == "uncertain"
    assert "load" in result["seat"]["next"] and "support" in result["seat"]["next"]


@pytest.mark.parametrize(("shift", "feedback", "expected"), [
    (0, True, "confirmed"), (2, True, "uncertain"), (7, True, "contradicted"),
    (0, False, "uncertain"), (7, False, "contradicted"),
])
def test_release_compares_distinct_features_after_partial_opening(placement, shift, feedback, expected):
    robot, scene, marks = placement
    robot._lite_mode = True
    if feedback:
        observe = scene.get_obs
        scene.get_obs = lambda: dict(observe(), additional_info={"custom_benchmark": {"benchmark_id": "custom10"}})
        robot.wait(1)  # Deliver an endpoint with actual joint feedback.
    args = marks()
    support = np.rint(args["edges"]["near"]).astype(int)
    load = support + [0, 28]
    initial = np.random.default_rng(43).integers(0, 256, (480, 640, 3), dtype=np.uint8)

    def check(delta):
        image = initial.copy()
        row, col = load
        image[row-7+delta:row+8+delta, col-7:col+8] = initial[row-7:row+8, col-7:col+8]
        with patch.object(robot, "image", return_value=image):
            return robot.contact_check("right", "release", step=robot.state().step, camera="cam_head",
                                       edges=dict(load=load + [delta, 0], support=support))

    robot.contact_check("right", "insert", step=robot.state().step, camera="cam_head", edges={"edge": support})
    assert check(0)["seat"]["status"] == "uncertain"
    assert check(0)["seat"]["status"] == "uncertain"
    assert robot.set_gripper("right", robot.OPEN, opening=.5).opening == pytest.approx(.5)
    marks()  # Deliver cam_head at the partial release endpoint.
    result = check(shift)
    assert result["seat"]["status"] == expected, result
    assert result["seat"]["relative_shift_px"] == shift
    if expected == "contradicted":
        assert result["status"] != "ready"
        before = scene.step_count
        # Reusing the same observation without the moving feature cannot restore authorization.
        repeated = robot.contact_check("right", "release", step=robot.state().step,
                                       camera="cam_head", edges=dict(edge=support))
        assert repeated["seat"]["status"] == "contradicted"
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == before
    else:
        assert result["status"] == "ready"
        assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
        assert "right" not in robot._seat_probes
