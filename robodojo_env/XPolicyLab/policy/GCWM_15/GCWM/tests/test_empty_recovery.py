"""Exercise empty-hand recovery without weakening closure or contact guards."""

import json

import pytest

from GCWM._backend import ContactEvidenceRequired, GraspEvidenceRequired
from GCWM.arms import ArmResult, ArmToolkit
from GCWM.execution_review import REVIEW_PROMPT, loss_candidate, review_messages
from GCWM.gripper import OVERTRAVEL_MM, STROKE_MM
from GCWM.hosts import robodojo_native as native
from GCWM.openai_runtime import run_openai_agent
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter, _small_vertical_grasp, precision_pick, world


def _enter(robot):
    xyz = [.25, -.15, .86]
    pre = dict(xyz=[.25, -.15, .94], pitch=90, yaw=0, roll=0, gripper=-1, gap_mm=25)
    entry = dict(xyz=xyz, path="line", grasp=_small_vertical_grasp(xyz))
    route = [dict(left=dict(hold=True), right=x) for x in (pre, entry)]
    assert robot.preview_routes([route])["next_move"]
    assert robot.move_both(**route[0]).reached
    assert robot.move_to(arm="right", **entry).reached
    return dict(xyz=[.25, -.15, .943], path="line")


def test_cancelled_grasp_can_only_reverse_the_measured_entry(precision_pick):
    robot, scene, _ = precision_pick
    retreat = _enter(robot)
    robot.grasp_check("right", cancel=True)
    hold = dict(hold=True)
    before = scene.step_count
    for change in (dict(path="joint"), dict(roll=15), dict(xyz=[.25, -.14, .90]),
                   dict(xyz=[.25, -.15, .84]), dict(xyz=[.25, -.15, .96])):
        candidate = {**retreat, **change}
        assert not robot.preview_both(hold, candidate)["feasible"]
        assert robot.move_to(arm="right", **candidate).blocked
    assert scene.step_count == before
    assert robot.preview_both(hold, retreat)["predicted_reached"]
    route = [dict(left=hold, right=dict(xyz=[.25, -.15, .885], path="line")),
             dict(left=hold, right=retreat)]
    assert robot.preview_routes([route])["next_move"]
    assert not robot.preview_routes([[route[0], route[1], route[0]]])["next_move"]
    assert robot.move_both(**route[0]).reached
    assert robot.move_to(arm="right", **retreat).reached
    assert not robot.move_both(**route[0]).reached
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)


def test_reversing_empty_entry_still_checks_collisions(precision_pick):
    robot, scene, evidence = precision_pick
    retreat = _enter(robot)
    robot.grasp_check("right", **evidence("right"))
    robot.grasp_check("right", cancel=True)
    before = scene.step_count
    robot.protect("barrier", [.25, -.15, .92], [.05, .06, .04])
    out = robot.move_to(arm="right", **retreat)
    assert out.blocked and "barrier" in out.reason
    assert before == scene.step_count
    robot.unprotect("barrier")
    assert robot.move_to(arm="right", **retreat).reached
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)


def test_new_payload_invalidates_empty_return_even_after_clear(precision_pick):
    robot, scene, _ = precision_pick
    retreat = _enter(robot)
    robot.grasp_check("right", cancel=True)
    robot.payload("right", [.03, .03, .02])
    robot.clear_payload("right")
    before = scene.step_count
    assert robot.move_to(arm="right", **retreat).blocked
    assert scene.step_count == before


class LossScene(Scene):
    """A measured spacer between the pads, followed by an unloaded hard stop."""
    arm = "left"
    span = .52

    def get_obs(self):
        obs = super().get_obs()
        obs["additional_info"] = {"custom_benchmark": {"benchmark_id": "custom10"}}
        return obs

    def step(self, action):
        _, *rest = super().step(action)
        self.grip[self.arm] = max(self.span, self.grip[self.arm])
        return self.get_obs(), *rest


def _pick(tmp_path, arm="left"):
    scene = LossScene([])
    scene.arm = arm
    host = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    host.state.on_delivery([dict(step=0, images={"cam_head": None})])()
    robot.grasp_check(scene.arm, step=0, camera="cam_head", aligned=True,
                      pads=("left pad on rim", "right pad on rim"), depth="both below lip")
    assert robot.set_gripper(scene.arm, robot.CLOSE).holding
    robot.payload(scene.arm, [.03, .03, .02])
    scene.span = OVERTRAVEL_MM / STROKE_MM
    return robot, scene


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("confirm", [True, False])
def test_measured_stop_after_narrowing_gets_one_new_review(tmp_path, arm, confirm):
    robot, scene = _pick(tmp_path, arm)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")

    def wait_at(gap_mm):
        scene.span = (gap_mm + OVERTRAVEL_MM) / STROKE_MM
        result = tools.execute_tool("python", {"code": "robo.wait(3)"})
        step = robot.state().step
        return step, result, loss_candidate(robot._ledger.records, step)

    step, first, candidate = wait_at(2.1)
    assert first.review_images[step].startswith("grasp_") and candidate is None
    _, unchanged, candidate = wait_at(2.1)
    assert not unchanged.review_images and candidate is None
    step, stopped, candidate = wait_at(0)
    assert candidate == arm
    assert stopped.review_images[step].endswith(f"_{step:04d}_review.jpg")
    assert stopped.result["motion_pause"]["step"] == step
    if confirm:
        assert robot._record_loss(arm, step)
        robot.clear_payload(arm)
        assert robot.set_gripper(arm, robot.OPEN).opening > .97
    else:
        _, unchanged, candidate = wait_at(0)
        assert not unchanged.review_images and candidate is None
        assert "motion_pause" not in unchanged.result
        robot.clear_payload(arm)
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper(arm, robot.OPEN)


@pytest.mark.parametrize("case", [
    "precleared", "no_review", "stale", "new_payload", "changed_before_review", "still_narrow", "fit",
])
def test_loss_confirmation_is_bound_to_the_original_motion(tmp_path, case):
    robot, scene = _pick(tmp_path)
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    if case == "still_narrow":
        scene.span = .205  # below the width estimator's limit but above the stop
    result = toolkit.execute_tool("python", {"code": "robo.wait(3)"})
    step = robot.state().step
    assert result.review_images[step].startswith("grasp_")
    candidate = loss_candidate(robot._ledger.records, step)
    if case == "still_narrow":
        assert candidate is None
    else:
        assert candidate == scene.arm
    if case == "precleared":
        robot.clear_payload(scene.arm)
        assert robot._record_loss(scene.arm, step)
        assert robot.set_gripper(scene.arm, robot.OPEN).opening > .97
        return
    if case == "changed_before_review":
        robot.payload(scene.arm, [.02, .04, .05])
        robot.clear_payload(scene.arm)
        assert not robot._record_loss(scene.arm, step)
    elif case == "fit":
        robot._fit_grasps.add(scene.arm)
        assert not robot._record_loss(scene.arm, step)
    elif case in ("stale", "new_payload"):
        assert robot._record_loss(scene.arm, step)
        if case == "stale":
            robot.wait(1)
            assert not robot._record_loss(scene.arm, step)
        else:
            robot.payload(scene.arm, [.02, .04, .05])
    robot.clear_payload(scene.arm)
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper(scene.arm, robot.OPEN)
    assert before == scene.step_count


def test_loss_review_only_extends_the_system_message_with_image_and_candidate():
    image = {"type": "image_url", "image_url": {"url": "offline"}}
    for arm, frame in (("right", None), (None, image), ("unknown", image), ("right", image)):
        system, data = review_messages(ArmResult({}), 4, None, frame, "", {}, [], [], loss_arm=arm)
        if arm == "right" and frame:
            assert '"empty_after_loss":"right"' in system["content"]
        else:
            assert system["content"] == REVIEW_PROMPT
        assert "empty_after_loss" not in str(data)


@pytest.mark.parametrize("reply", ["left", "right", None])
@pytest.mark.parametrize("staged", [False, True])
def test_open_after_loss_requires_matching_visual_verdict_and_clear(tmp_path, reply, staged):
    robot, scene = _pick(tmp_path)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    calls = iter(["robo.wait(3)"] * (2 if staged else 1) + ["robo.clear_payload('left')"])
    review = []

    def post(url, body, timeout):
        if "tools" not in body:
            review.append(body["messages"])
            content = json.dumps(dict(advice="Recover.", failure=dict(
                approach="carry", evidence="Part visible on the table", retry_if="Regrasp",
                empty_after_loss=reply)))
            return 200, {"choices": [{"message": {"content": content}}]}
        code = next(calls, None)
        if code == "robo.wait(3)":
            gap = 2.1 if staged and not review else 0
            scene.span = (gap + OVERTRAVEL_MM) / STROKE_MM
        args = dict(code=code) if code else dict(status="success", summary="tested")
        call = dict(id=str(len(review)), type="function", function=dict(
            name="python" if code else "finish", arguments=json.dumps(args)))
        return 200, {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}

    run_openai_agent("test", [], tools, model="offline", base_url="offline", api_key=None, max_turns=4,
                     budget_s=120, out_dir=tmp_path / "run", transport=post, execution_reviewer=True)
    assert len(review) == (2 if staged else 1)
    if staged:
        assert review[0][0]["content"] == REVIEW_PROMPT
    system, observation = review[-1]
    assert system["role"] == "system" and '"empty_after_loss":"left"' in system["content"]
    assert "empty_after_loss" not in str(observation)
    before = scene.step_count
    if reply == scene.arm:
        assert robot.set_gripper(scene.arm, robot.OPEN).opening > .97
        assert scene.step_count > before
        with pytest.raises(GraspEvidenceRequired):
            robot.set_gripper(scene.arm, robot.CLOSE)
    else:
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper(scene.arm, robot.OPEN)
        assert scene.step_count == before
