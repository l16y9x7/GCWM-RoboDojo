"""A post-close question cannot arm a second Pick or prove a pickup."""

from copy import deepcopy

import pytest

from GCWM._backend import GraspEvidenceRequired
from GCWM.gripper import OVERTRAVEL_MM, STROKE_MM, opening_for_gap
from GCWM.hosts import robodojo_native as native
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_empty_recovery import LossScene
from .test_lite_retention import _loss, _separated
from .test_robodojo_colour import Segmenter, _centred_grasp, _grasp_entry


def _setup(tmp_path, arm="right", *, lite=True, span=18):
    scene = LossScene([])
    scene.arm = arm
    scene.span = (span + OVERTRAVEL_MM) / STROKE_MM
    host = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._lite_mode = robot._ledger.memory.lite_mode = lite
    robot._ledger.memory.enable_graph()
    robot.objects(["item"])
    robot._ledger.memory.sync_plan(dict(
        milestones=[dict(id=1, status="active", target="move", refs=["O1"])], next_id=1))

    def marks(side=arm):
        step = robot.state().step
        host.state.on_delivery([dict(step=step, images={"cam_head": None})])()
        return dict(step=step, camera="cam_head", aligned=True, pads=("left edge", "right edge"),
                    depth="both pads below rim")

    return robot, scene, marks


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("paired", [True, False])
def test_lite_pick_phase_is_read_only_after_closure(tmp_path, arm, paired):
    robot, scene, marks = _setup(tmp_path, arm)
    other = "right" if arm == "left" else "left"
    grasp = _centred_grasp(robot, arm)
    check = robot.grasp_check(arm, **marks(), grasp=grasp)
    assert check["status"] == "ready" and check["ready"] is True
    if paired:
        out = robot.move_both(**{arm: dict(gripper=robot.CLOSE), other: dict(hold=True)})
        assert getattr(out, arm).holding
    else:
        assert robot.set_gripper(arm, robot.CLOSE).holding
    before = scene.step_count
    memory = robot._ledger.memory
    original = deepcopy(memory._holds)
    for fields in [dict(grasp=grasp, **marks()), marks(), {}]:
        result = robot.grasp_check(arm, **fields)
        assert result["status"] == "post_close" and result["phase"] == "closure_stop"
        assert result["ready"] is False and result["step"] == robot.state().step
        assert memory._holds == original and arm not in robot._grasp_checks
        assert arm in robot._precision_release_arms and arm in robot._supporting
    assert scene.step_count == before and not robot._ledger.motion_pause
    robot.payload(arm, [.03] * 3)
    assert robot.grasp_check(arm)["phase"] == "load_declared"
    assert robot.grasp_check(arm, aligned=False)["phase"] == "needs_review"
    assert robot.grasp_check(other, **marks(other))["ready"]
    cancel = robot.grasp_check(arm, cancel=True)
    assert cancel["status"] == "cancelled" and not cancel["ready"]
    assert memory._holds == original and arm in robot._precision_release_arms


def test_measured_entry_and_in_place_release_then_repinch(tmp_path):
    robot, scene, marks = _setup(tmp_path, span=41)
    entry = _grasp_entry()
    assert robot.move_to(arm="right", **entry).reached
    result = robot.grasp_check("right")
    assert result["basis"] == "measured_geometry" and result["ready"] is True
    assert robot.set_gripper("right", robot.CLOSE).holding
    first = robot._ledger.memory._holds["right"]["cycle"]
    assert not robot.grasp_check("right", **marks(), grasp=entry["grasp"])["ready"]
    widened = robot.set_gripper("right", robot.OPEN, gap_mm=52)
    assert widened.opening == pytest.approx(opening_for_gap(52), abs=.001)
    assert robot.grasp_check("right")["phase"] == "releasing"
    assert robot.grasp_check("right", **marks(), grasp=entry["grasp"])["ready"]
    negative = robot.grasp_check("right", aligned=False)
    assert negative["status"] == "needs_view" and not negative["ready"]
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert robot.grasp_check("right", **marks(), grasp=entry["grasp"])["ready"]
    assert robot.set_gripper("right", robot.CLOSE).holding
    assert robot._ledger.memory._holds["right"]["cycle"] > first
    assert robot.set_gripper("right", robot.OPEN).opening > .97
    pending = robot.grasp_check("right")
    assert pending["status"] == "awaiting_evidence" and not pending["ready"]
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert robot.grasp_check("right", **marks(), grasp=entry["grasp"])["ready"]


@pytest.mark.parametrize("span", [0, 2])
def test_empty_stop_or_thin_object_does_not_confirm_hold(tmp_path, span):
    robot, scene, marks = _setup(tmp_path, span=span)
    assert robot.grasp_check("right", **marks())["ready"]
    assert robot.set_gripper("right", robot.CLOSE).holding is None
    for tags in [marks(), {}]:
        report = robot.grasp_check("right", **tags)
        assert report["phase"] == "unconfirmed" and not report["ready"]
        assert robot._grasp_checks["right"].retry_on_open
    assert robot.set_gripper("right", robot.OPEN, gap_mm=42).steps_used
    assert robot.grasp_check("right", **marks(), grasp=_centred_grasp(robot, "right"))["ready"]


def test_fresh_entry_after_empty_push_uses_normal_authorization(tmp_path):
    robot, scene, marks = _setup(tmp_path, span=0)
    assert robot.set_gripper("right", robot.CLOSE).holding is None
    assert robot.set_gripper("right", robot.OPEN, gap_mm=52).steps_used
    entry = _grasp_entry()
    assert robot.move_to(arm="right", **entry).reached
    assert robot._ledger.memory._holds["right"]["status"] == "releasing"
    assert robot.grasp_check("right")["ready"]
    assert robot.grasp_check("right", aligned=False)["status"] == "needs_view"
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert robot.grasp_check("right", **marks(), grasp=entry["grasp"])["ready"]
    scene.span = opening_for_gap(41)
    assert robot.set_gripper("right", robot.CLOSE).holding


def test_slip_and_confirmed_loss_override_historical_stop(tmp_path):
    robot, scene = _loss(tmp_path)
    held = deepcopy(robot._ledger.memory._holds)
    assert robot.grasp_check("right")["phase"] == "needs_review"
    assert robot.grasp_check("right", aligned=False)["phase"] == "needs_review"
    assert robot.grasp_check("right", aligned=True)["phase"] == "needs_review"
    assert robot.grasp_check("right", cancel=True)["status"] == "cancelled"
    assert robot._ledger.memory._holds == held and "right" in robot._disputed_holds
    assert _separated(robot)["confirmed_empty"] == "right"
    assert robot.grasp_check("right")["phase"] == "lost"
    robot.clear_payload("right")
    assert robot.grasp_check("right")["phase"] == "lost"
    assert robot.set_gripper("right", robot.OPEN).opening > .97
    assert robot.grasp_check("right")["status"] == "awaiting_evidence"


def test_original_standard_confirmation_and_evidence_checks(tmp_path):
    robot, scene, marks = _setup(tmp_path, lite=False)
    grasp = _centred_grasp(robot, "right")
    assert robot.grasp_check("right", **marks(), grasp=grasp) == dict(status="ready", arm="right", step=0)
    assert robot.set_gripper("right", robot.CLOSE).holding
    with pytest.raises(GraspEvidenceRequired, match="Jaw gap"):
        robot.grasp_check("right", **marks(), grasp=grasp)
