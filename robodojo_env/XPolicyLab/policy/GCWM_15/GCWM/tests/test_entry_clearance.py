"""Public preflight explanations for a measured, vertically approaching gripper."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools

from .test_hand_envelope import REST, rig


def _vertical(arm, *, distance=.035, mark=None, offset=.003, span=.123):
    p = rig()
    target = np.eye(4)
    target[:3, 3] = [.25 if arm == "right" else -.25, -.15, .95]
    target[:3, :3] = kin.orientation(90, 0, 0)
    q = kin.best_solution(arm, target, REST[arm], pos_tol=1e-5, rot_tol_deg=.001).q
    p.env.get_obs()["state"][f"{arm}_arm_joint_state"] = list(q)
    pose = kin.fk(arm, q)
    tcp, axes = kin.tcp(pose), pose[:3, :3]
    x = distance if mark is None else mark
    marks = tcp + np.array([[x, -.01, 0], [x, .01, 0]]) @ axes.T
    spec = dict(xyz=(tcp + distance * axes[:, 0]).tolist(), path="line",
                grasp=dict(contacts=marks.tolist(), width_mm=20, error_mm=.5))
    scene = {}
    for sign in [-1, 1]:
        center = pose[:3, 3] + axes @ [.145, offset + sign * (span / 2 + .003), 0]
        kin.update_scene(scene, "protect", name=str(sign), center=center,
                         size=[.006, .065, .04], margin=0)
    return p, scene, {a: (spec if a == arm else dict(hold=True)) for a in kin.ARMS}


@pytest.mark.parametrize("arm", kin.ARMS)
@pytest.mark.parametrize("offset", [-.003, .003])
def test_centering_suggestion_passes_recheck_without_changing_contacts(arm, offset):
    p, scene, segment = _vertical(arm, offset=offset)
    original = deepcopy(segment)
    preview = tools.preview_both(p, REST, scene=scene, **segment)
    paired = tools.preview_routes(p, REST, [[segment]], scene=scene)["routes"][0]
    assert not preview["feasible"] and not paired["predicted_reached"]
    assert preview["collision"] == paired["collision"]
    assert segment == original and not p.env.actions
    c = preview["collision"]
    assert c["hand_section"] == "finger_base"
    entry = c["entry"]
    assert entry["status"] == "blocked_before_contact"
    assert 19.5 < entry["blocked_at_mm"] < 21.
    assert entry["min_advance_mm"] == pytest.approx(30.5, abs=.1)
    assert "passes this segment" in preview["reason"]
    segment[arm]["xyz"] = entry["centered_xyz"]
    assert tools.preview_both(p, REST, scene=scene, **segment)["predicted_reached"]
    assert not p.env.actions


@pytest.mark.parametrize("mode", ["narrow", "palm", "gap", "maximum", "refused", "load"])
def test_no_centering_suggestion_when_other_checks_fail(mode):
    p, scene, specs = _vertical("right", distance=.04 if mode == "palm" else .035,
                               span=.118 if mode == "narrow" else .123)
    args = {}
    if mode in ("gap", "maximum"):
        specs["right"]["grasp"]["width_mm"] = 90 if mode == "maximum" else 41
    if mode == "refused":
        specs["right"]["_entry_refusal"] = "Complete the approach. Confirm before closing."
    if mode == "load":
        args["loaded_arms"] = ["right"]
    result = tools.preview_both(p, REST, **specs, scene=scene, **args)
    assert not result["feasible"] and not p.env.actions
    assert "centered_xyz" not in result["collision"].get("entry", {})
    if mode == "refused":
        assert "Complete the approach" in result["reason"]
    if mode == "maximum":
        assert "max 88" in result["reason"]
    if mode == "gap":
        assert result["collision"]["entry"]["status"] == "insufficient_gap"


def test_no_shorter_entry_when_already_colliding():
    p, scene, specs = _vertical("right", distance=.005, mark=.002)
    q = p.env.get_obs()["state"]["right_arm_joint_state"]
    pose = kin.fk("right", q)
    point = pose[:3, 3] + pose[:3, :3] @ [.095, .049, 0]
    kin.update_scene(scene, "protect", name="post", center=point, size=[.003] * 3, margin=0)
    result = tools.preview_both(p, REST, scene=scene, **specs)
    assert result["collision"]["entry"]["status"] == "blocked_at_start"
    assert "shorter" not in result["reason"] and not p.env.actions


def test_recheck_shorter_entry_only_if_pad_range_precedes_collision():
    p, scene, specs = _vertical("left", mark=.019)
    result = tools.preview_both(p, REST, **specs, scene=scene)
    assert result["collision"]["entry"]["status"] == "check_shorter_entry"
    assert not result["feasible"] and not p.env.actions
    specs["left"]["xyz"][2] += .017
    assert tools.preview_both(p, REST, **specs, scene=scene)["predicted_reached"]


@pytest.mark.parametrize("variation", ["joint", "diagonal", "turn"])
def test_no_axial_limit_for_incompatible_path(variation):
    p, scene, specs = _vertical("right")
    if variation == "joint":
        specs["right"]["path"] = "joint"
    if variation == "diagonal":
        specs["right"]["xyz"][1] += .01
    if variation == "turn":
        specs["right"].update(pitch=85, yaw=0, roll=0)
    result = tools.preview_both(p, REST, **specs, scene=scene)
    assert not result["feasible"] and not p.env.actions
    assert "entry" not in result["collision"]
