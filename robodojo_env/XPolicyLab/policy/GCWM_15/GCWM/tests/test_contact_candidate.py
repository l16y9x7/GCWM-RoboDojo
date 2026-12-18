"""Optional contact arguments from blocked sweeps, without issuing a command."""
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools
from GCWM.hosts.robodojo_scene import validate_contact

REST = {a: [0.] * 6 for a in kin.ARMS}
HOLD = {a: {"hold": True} for a in kin.ARMS}
POSE = {a: kin.fk(a, REST[a]) for a in kin.ARMS}
SMALL = [.002] * 3


@pytest.fixture
def rig():
    state = {f"{a}_arm_joint_state": q.copy() for a, q in REST.items()}
    state.update({f"{a}_ee_joint_state": [1.] for a in kin.ARMS})
    env = SimpleNamespace(get_obs=lambda: {"state": state},
                          step=lambda _: pytest.fail("unexpected motion"))
    return SimpleNamespace(env=env, _check_cancelled=lambda: None)


def local(arm, offset):
    p = POSE[arm]
    return kin.tcp(p) + p[:3, :3] @ offset


def holding_at(giver, xyz):
    p = POSE[giver]
    offset = p[:3, :3].T @ (xyz - kin.tcp(p))
    return kin.update_scene({}, "payload", arm=giver, size=SMALL, offset=offset)


@pytest.mark.parametrize("giver,receiver", [("left", "right"), ("right", "left")])
def test_receiver_closure_suggests_fingers_not_carrier_and_never_grants_contact(
    rig, giver, receiver,
):
    target = kin.tcp(POSE[receiver])
    scene = holding_at(giver, target)
    move = dict(HOLD, handoff=dict(receiver=receiver, stage="approach"))
    move[receiver] = dict(xyz=target.tolist(), pitch=0., yaw=0., roll=0.)
    blocked = tools.preview_both(rig, REST, **move, scene=scene)
    assert not blocked["feasible"]
    hit = blocked["collision"]
    assert hit["arm"] == giver and hit["body"] == "payload"
    candidate = hit["contact_candidate"]
    assert candidate == dict(arm=receiver, body="gripper", obstacle=giver + "_payload", start=1.)
    assert "intended" in hit["contact_note"]
    assert validate_contact(scene, candidate) == candidate
    retry = tools.preview_both(rig, REST, **move, scene=scene, contact=candidate)
    assert retry["feasible"] and retry["predicted_reached"]
    refused = tools.move_both(rig, REST, **move, scene=scene)
    assert refused["blocked"] and refused["steps_used"] == 0 and refused["collision"] == hit


def test_finger_contact_with_a_named_object_is_local_to_the_command(rig):
    scene = kin.update_scene({}, "protect", name="part", center=kin.tcp(POSE["right"]),
                             size=SMALL, margin=0)
    move = dict(HOLD, right=dict(gripper=1))
    hit = tools.preview_routes(rig, REST, [[move]], scene=scene)["routes"][0]["collision"]
    candidate = hit["contact_candidate"]
    assert candidate == dict(arm="right", body="gripper", obstacle="part", start=0.)
    assert "initial" in hit["contact_note"]
    assert tools.preview_both(rig, REST, **move, scene=scene, contact=candidate)["feasible"]
    assert tools.grip(rig, scene=scene)["collision"]["contact_candidate"] == candidate


@pytest.mark.parametrize("obstacle", ["right gripper", "table"])
def test_payload_contact_with_scene_obstacle_does_not_infer_identity_from_display_name(
    rig, obstacle,
):
    point = local("left", [0, 0, -.16] if obstacle == "table" else [.16, 0, 0])
    scene = holding_at("left", point)
    if obstacle != "table":
        scene = kin.update_scene(scene, "protect", name=obstacle, center=point,
                                 size=SMALL, margin=0)
    hit = tools.preview_both(rig, REST, **HOLD, scene=scene)["collision"]
    candidate = hit["contact_candidate"]
    assert candidate == dict(arm="left", body="payload", obstacle=obstacle, start=0.)
    assert tools.preview_both(rig, REST, **HOLD, scene=scene, contact=candidate)["feasible"]
    assert "contact_candidate" not in tools.wait(rig, scene=scene)["collision"]


def test_candidate_keeps_exact_start_of_first_blocked_interval():
    point = local("left", [.16, 0, 0])
    scene = kin.update_scene(holding_at("left", point), "protect", name="post",
                             center=point, size=SMALL, margin=0)
    start = dict(REST, left=np.array([-.019, 0., 0., 0., 0., 0.]))
    end = dict(REST, left=-start["left"])
    issue = kin.pair_path_issue(start, end, scene=scene)
    candidate = issue.contact_candidate
    assert 0 < candidate["start"] < 1
    assert not kin.pair_path_issue(start, end, scene=scene, contact=candidate)
    # Never suggest expanding an intentional contact already limited to a later phase.
    early = kin.pair_path_issue(start, end, scene=scene, contact=dict(candidate, start=1.))
    assert early and early.contact_candidate is None


@pytest.mark.parametrize("kind", [
    "palm", "opposite_palm", "memory_guard", "recheck_offset", "unnamed",
])
def test_no_candidate_for_unpermitted_or_disputed_contact(rig, kind):
    center = local("left", [-.07, 0, 0]) if "palm" in kind else kin.tcp(POSE["left"])
    if kind == "opposite_palm":
        scene = holding_at("right", center)
    else:
        scene = kin.update_scene({}, "protect", name="part", center=center, size=SMALL, margin=0)
        if kind == "unnamed":
            scene["obstacles"][""] = scene["obstacles"].pop("part")
        elif kind != "palm":
            scene["obstacles"]["part"][kind] = True if kind == "memory_guard" else [.01, 0, 0]
    result = tools.preview_both(rig, REST, left=dict(gripper=1), right=HOLD["right"], scene=scene)
    assert not result["feasible"]
    assert "contact_candidate" not in result["collision"]
