"""In-stroke retention checks use only joint feedback and existing wrist RGB."""

import numpy as np
import pytest

from GCWM.gripper import opening_for_gap
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools
from GCWM.scene_memory import SceneMemory

from .test_robodojo_motion import _pose, _Primitives, _SimArms


def _rgb(dx=0, dy=0, bg=(124, 83, 71), shade=0):
    rgb = np.full((480, 640, 3), bg, dtype=np.uint8)
    color = np.array([65, 158, 206]) + shade
    yy, xx = np.ogrid[:480, :640]
    rgb[(xx - 320) ** 2 + (yy - 312) ** 2 <= 38**2] = color
    rgb[88 + dy : 322 + dy, 298 + dx : 342 + dx] = color
    return rgb


def _carry(arm="right", measured=True, image=None, loss=None):
    env = _SimArms()
    prim = _Primitives(env)
    env.grip[arm] = env.block[arm] = opening_for_gap(18)
    prim._grip_commands = {arm: 0.0}
    read, step = env.get_obs, env.step
    if image:
        # Reuse the same array on purpose.
        frame = image(0).copy()
        env.vision[f"cam_{arm}_wrist"] = {"color": frame}

    def get_obs():
        obs = read()
        if measured:
            obs["additional_info"] = {"custom_benchmark": {"benchmark_id": "custom10"}}
        return obs

    def act(action):
        if env.step_count + 1 == loss:
            env.block.pop(arm)
        if image:
            frame[:] = image(env.step_count + 1)
        return step(action)

    env.get_obs, env.step = get_obs, act
    return prim


@pytest.mark.parametrize("arm", kin.ARMS)
@pytest.mark.parametrize("moving", [False, True])
@pytest.mark.parametrize("lite", [False, True])
def test_stop_pair_on_actual_gap_collapse_including_held_arm(arm, moving, lite):
    prim = _carry(arm, loss=2)
    if lite:
        prim._scene_memory = SceneMemory()
        prim._scene_memory.lite_mode = True
    active = arm if moving else next(s for s in kin.ARMS if s != arm)
    spec = dict(xyz=[-0.25 if active == "left" else 0.25, -0.15, 0.90], pitch=90, yaw=0, gripper=0)
    kwargs = {a: spec if a == active else {"hold": True} for a in kin.ARMS}
    home = prim.env.joints.copy()
    pre = tools.preview_both(prim, home, loaded_arms=[arm], **kwargs)
    assert pre["feasible"] and pre["paired_targets"] > 2 and not prim.env.actions
    assert not hasattr(prim, "_carry_references")
    out = tools.move_both(prim, home, loaded_arms=[arm], **kwargs)
    assert out["blocked"] and not out["reached"]
    assert out["steps_used"] == len(prim.env.actions) == 2
    if lite:
        assert out["reason"] == f"suspected drop: {arm}"
    assert out["grasp_alerts"] == {
        arm: dict(kind="gap_collapse", initial_gap_mm=18.0, gap_mm=0.0, step_in_action=2)
    }
    assert all(a[arm + "_ee_joint_state"] == [0.0] for a in prim.env.actions)


def test_collapse_in_one_arm_move_is_visible_before_endpoint():
    prim = _carry(loss=3)
    result = tools.move_pose(
        prim, prim.env.joints.copy(), [0.25, -0.15, 0.9], pitch=90, yaw=0, loaded_arms=["right"]
    )
    assert result["blocked"] and not result["reached"] and result["steps_used"] == 3
    assert result["grasp_alerts"]["right"]["kind"] == "gap_collapse"


def test_collapse_while_other_gripper_is_closing_stops_stroke():
    prim = _carry(loss=1)
    result = tools.grip(prim, "left", loaded_arms=["right"])
    assert result["blocked"] and result["holding"] is None
    assert result["steps_used"] == 1 and "right" in result["grasp_alerts"]


def test_limited_command_is_not_a_measured_gap():
    prim = _carry(measured=False, loss=1)
    assert tools.wait(prim, 10, loaded_arms=["right"]) == dict(steps_used=10, truncated=False)


@pytest.mark.parametrize("opening", [None, 0.52])
def test_deliberate_open_is_not_slip_or_a_new_reference(opening):
    prim = _carry()
    tools.wait(prim, 2, loaded_arms=["right"])
    assert "right" in prim._carry_references
    out = tools.grip(prim, "right", -1, opening=opening, loaded_arms=["right"])
    assert "grasp_alerts" not in out and not prim._carry_references
    tools.wait(prim, 10, loaded_arms=["right"])
    assert not prim._carry_references


@pytest.mark.parametrize("delta", [(0, -12), (10, 0)])
def test_wait_uses_two_coherent_samples_and_preserves_anchor_between_calls(delta):
    pytest.importorskip("cv2")
    old, shifted = _rgb(), _rgb(*delta)
    prim = _carry(image=lambda step: shifted if step else old)
    assert "grasp_alerts" not in tools.wait(prim, 4, loaded_arms=["right"])
    out = tools.wait(prim, 12, loaded_arms=["right"])
    assert out["blocked"] and out["steps_used"] == 4
    alarm = out["grasp_alerts"]["right"]
    assert alarm["kind"] == "visual_shift" and alarm["delta_xy_px"] == list(delta)
    assert "right" not in prim._carry_references
    # A stationary reobservation is not another alarm.
    assert "grasp_alerts" not in tools.wait(prim, 10, loaded_arms=["right"])


@pytest.mark.parametrize(
    "variant", ["single", "occluded", "exposure", "minor", "background", "opposite"]
)
def test_wait_no_visual_pause_on_inconclusive_evidence(variant):
    old = _rgb()
    changed = {
        "single": _rgb(0, -12),
        "occluded": np.zeros_like(old),
        "minor": _rgb(2, 2),
        "exposure": _rgb(shade=20),
        "background": _rgb(bg=(45, 65, 170)),
        "opposite": _rgb(0, -12),
    }[variant]
    opposite = _rgb(0, 12)

    def image(step):
        if not step or (step > 4 and variant == "single"):
            return old
        if step > 4 and variant == "opposite":
            return opposite
        return changed

    prim = _carry(image=image)
    assert tools.wait(prim, 8, loaded_arms=["right"]) == dict(steps_used=8, truncated=False)


def test_blocked_release_does_not_erase_carry_reference(monkeypatch):
    prim = _carry()
    tools.wait(prim, 2, loaded_arms=["right"])
    anchor = prim._carry_references["right"]
    monkeypatch.setattr(tools, "_observed_issue", lambda *args: "obstacle")
    out = tools.grip(prim, "right", -1, loaded_arms=["right"], scene={"obstacles": {"box": {}}})
    assert out["blocked"] and out["steps_used"] == 0
    assert prim._carry_references["right"] is anchor


def test_uncertain_transport_discards_wrist_reference():
    prim = _carry()
    tools.wait(prim, 1, loaded_arms=["right"])
    assert prim._carry_references

    def lose(_):
        raise RuntimeError("lost response")

    prim.env.step = lose
    with pytest.raises(RuntimeError, match="lost response"):
        tools.wait(prim, 1, loaded_arms=["right"])
    assert not prim._carry_references


def _insert_plan(prim, arm="right"):
    pose = _pose([0.25 if arm == "right" else -0.25, -0.15, 0.93], 90, 0)
    start = kin.best_solution(arm, pose, [0.0] * 6)
    assert start.ok
    prim.env.joints[arm] = list(start.q)
    tcp = kin.tcp(kin.fk(arm, start.q))
    return dict(
        arm=arm,
        entry_xyz=tcp - [0, 0, 0.04],
        direction=[0, 0, -1],
        tip_offset=[0, 0, -0.02],
        depth=0.02,
        speed=0.25,
        tolerance=0.003,
    )


@pytest.mark.parametrize("arm", kin.ARMS)
@pytest.mark.parametrize("loss", [2, None])
def test_insert_monitors_squeezing_hand_before_payload_registration(arm, loss):
    prim = _carry(arm, loss=loss)
    plan = _insert_plan(prim, arm)
    preview = tools.insert(prim, **plan, preview=True)
    assert preview["planned_steps"] > 2 and not prim.env.actions
    assert not hasattr(prim, "_carry_references")
    result = tools.insert(prim, **plan)
    if loss:
        assert result["blocked"] and not result["reached"]
        assert result["steps_used"] == len(prim.env.actions) == loss
        assert result["grasp_alerts"] == {
            arm: dict(kind="gap_collapse", initial_gap_mm=18.0, gap_mm=0.0, step_in_action=loss)
        }
    else:
        assert result["reached"] and "grasp_alerts" not in result
        assert result["steps_used"] == preview["planned_steps"]
    assert all(a[arm + "_ee_joint_state"] == [0.0] for a in prim.env.actions)


@pytest.mark.parametrize("variant", ["command", "opening"])
def test_insert_does_not_convert_command_feedback_or_an_opening_into_loss(variant):
    prim = _carry(measured=variant != "command", loss=2)
    plan = _insert_plan(prim)
    if variant == "opening":
        prim._grip_commands["right"] = opening_for_gap(54)
    result = tools.insert(prim, **plan)
    assert result["reached"] and "grasp_alerts" not in result
    assert not prim._carry_references


@pytest.mark.parametrize("tracked", ["left", "right"])
def test_insert_contact_changes_only_suppress_the_working_wrist_view(tracked):
    pytest.importorskip("cv2")
    old, shifted = _rgb(), _rgb(0, -12)
    prim = _carry(tracked, image=lambda t: shifted if t else old)
    plan = _insert_plan(prim)
    if tracked == "left":
        prim._holds = {"left": (prim.env.joints["left"], 0.0)}
    result = tools.insert(prim, **plan)
    if tracked == "left":
        assert result["blocked"] and result["steps_used"] == 8
        assert result["grasp_alerts"]["left"]["kind"] == "visual_shift"
    else:
        assert result["reached"] and "grasp_alerts" not in result
        # Carry resumes from a fresh visual anchor outside the insertion.
        assert "grasp_alerts" not in tools.wait(prim, 8, loaded_arms=["right"])
        assert not prim._carry_references["right"].gap_only


def test_insert_loss_cannot_create_valid_seat(tmp_path):
    from .test_robodojo_colour import (
        RobodojoOfficialColourRobot,
        Scene,
        Segmenter,
        _witness_insert,
        native,
    )

    class Measured(Scene):
        lost_at = None

        def get_obs(self):
            if self.lost_at is None or self.step_count < self.lost_at:
                self.grip["right"] = max(self.grip["right"], opening_for_gap(18))
            obs = super().get_obs()
            obs["additional_info"] = {"custom_benchmark": {"benchmark_id": "custom10"}}
            return obs

    scene = Measured([])
    host = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    assert robot.move_to([0.25, -0.15, 0.93], pitch=90, gripper=robot.CLOSE).reached
    robot.payload("right", [0.01, 0.01, 0.02])
    entry = np.asarray(robot.state().right.tcp_pos) - [0, 0, 0.04]
    args = dict(target=entry, direction=[0, 0, -1], tip_offset=[0, 0, -0.02], depth=0.02)
    assert robot.insert(**args, preview=True)["feasible"]
    _witness_insert(robot, {"edge": entry})
    scene.lost_at = scene.step_count + 2
    result = robot.insert(**args)
    assert result["blocked"] and not result["reached"] and result["steps_used"] == 2
    assert result["grasp_alerts"]["right"]["kind"] == "gap_collapse"
    assert "right" not in robot._release_supports
