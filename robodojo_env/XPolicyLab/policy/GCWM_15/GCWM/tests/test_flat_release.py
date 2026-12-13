"""Check support from delivered views through the actual motion dispatch."""

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_native as native
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


@pytest.fixture
def placement(tmp_path):
    scene = Scene([])
    scene.grip["right"] = .3
    host = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))

    def marks(*, deliver=True, centre=None):
        state = robot.state()
        if deliver:
            host.state.on_delivery([dict(step=state.step, images={"cam_head": None})])()
        if centre is None:
            centre = state.right.tcp_pos
        near, far = robot.project(np.asarray(centre) + [[0, -.015, 0], [0, .015, 0]])
        return dict(step=state.step, camera="cam_head", edges={"near": near, "far": far},
                    flat_support=True)

    return robot, scene, marks


def test_flat_release_requires_explicit_current_delivered_head_edges(placement):
    robot, scene, marks = placement
    with pytest.raises(ContactEvidenceRequired, match="unavailable"):
        robot.contact_check("right", "release", **marks(deliver=False))
    args = marks()
    near = args["edges"]["near"]
    for invalid in (
        dict(flat_support=False), dict(flat_support=1), dict(step=True),
        dict(camera="cam_left_wrist"), dict(camera="cam_right_wrist"),
        dict(edges={"near": near}), dict(edges={"near": near, " NEAR ": near + 9}),
        dict(edges={"near": near, "far": near + 4}),
        dict(edges={"near": near, "far": (np.nan, 0)}),
        dict(edges={"near": near, "far": (480, 0)}),
        dict(edges={**args["edges"], "extra": (2, 5)}),
    ):
        assert robot.contact_check("right", "release", **args)["status"] == "ready"
        with pytest.raises(ContactEvidenceRequired):
            robot.contact_check("right", "release", **{**args, **invalid})
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == 0
    with pytest.raises(ContactEvidenceRequired):
        robot.contact_check("right", "insert", **args)


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("split", [False, True])
def test_flat_release_uses_working_views_without_moving_observer(placement, arm, split):
    robot, scene, _ = placement
    scene.grip[arm] = .3
    state = robot.state()
    wrist = f"cam_{arm}_wrist"
    cameras = {"near": "cam_head" if split else wrist, "far": wrist}
    host = robot._backend.toolkit.state
    host.on_delivery([dict(step=state.step, images=dict.fromkeys(cameras.values()))])()
    tcp = np.array(state.arm(arm).tcp_pos)
    edges = {"near": robot.project(tcp - [0, .015, 0], cameras["near"]),
             "far": robot.project(tcp + [.015, 0, 0], wrist)}
    before = dict(scene.joints)
    result = robot.contact_check(arm, "release", step=state.step, camera=cameras if split else wrist,
                                 edges=edges, flat_support=True)
    assert result["status"] == "ready" and scene.step_count == 0
    if split:
        cameras.clear()
        assert robot._ledger.records[-1].kwargs["camera"] == {"near": "cam_head", "far": wrist}
    assert robot.set_gripper(arm, robot.OPEN).opening == pytest.approx(1.)
    assert scene.joints == before


@pytest.mark.parametrize("error", ["undelivered", "unknown", "missing", "extra", "duplicate", "wrong"])
def test_split_support_rejects_bad_evidence_without_preserving_open(placement, error):
    robot, scene, marks = placement
    args = marks()
    robot.contact_check("right", "release", **args)
    cam = "cam_right_wrist"
    if error != "undelivered":
        robot._backend.toolkit.state.on_delivery([dict(step=0, images={cam: None})])()
    cameras = {"near": "cam_head", "far": cam}
    far = np.array(robot.state().right.tcp_pos) + [0, -.015 if error == "duplicate" else .015, 0]
    args["edges"]["far"] = robot.project(far, cam)
    if error == "unknown":
        cameras["far"] = "unavailable"
    elif error == "missing":
        del cameras["far"]
    elif error == "extra":
        cameras["other"] = "cam_head"
    elif error == "wrong":
        args["edges"]["far"] = [10, 10]
    with pytest.raises(ContactEvidenceRequired):
        robot.contact_check("right", "release", **{**args, "camera": cameras})
    with pytest.raises(ContactEvidenceRequired, match="cam_head and cam_right_wrist first") as error_info:
        robot.set_gripper("right", robot.OPEN)
    assert "using current views" in str(error_info.value) and "observer" not in str(error_info.value)
    assert scene.step_count == 0


def test_wrist_mark_above_support_cannot_use_oversized_load_sphere(placement):
    robot, scene, marks = placement
    args = marks()
    cam = "cam_right_wrist"
    robot._backend.toolkit.state.on_delivery([dict(step=0, images={cam: None})])()
    robot.payload("right", [.18, .036, .136], [.02, 0., .015], margin=.001)
    args["camera"] = {"near": "cam_head", "far": cam}
    for rc in [(10, 10), (10, 630), (470, 10), (470, 630)]:
        args["edges"]["far"] = rc
        with pytest.raises(ContactEvidenceRequired, match="support for far"):
            robot.contact_check("right", "release", **args)
    assert scene.step_count == 0


def test_flat_release_checks_each_widening_after_a_precision_pick(placement):
    robot, scene, marks = placement
    marks()
    robot.grasp_check("right", step=0, camera="cam_head", aligned=True,
                      pads=("near pad on rim", "far pad on rim"), depth="both below lip")
    robot.set_gripper("right", robot.CLOSE)
    robot.payload("right", [.03, .03, .02])
    with pytest.raises(ContactEvidenceRequired, match="flat_support=True"):
        robot.set_gripper("right", robot.OPEN)
    first = marks()
    assert robot.contact_check("right", "release", **first)["status"] == "ready"
    assert robot._ledger.records[-1].kwargs["flat_support"] is True
    assert robot.set_gripper("right", robot.OPEN, opening=.6).opening == pytest.approx(.6)
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    with pytest.raises(ContactEvidenceRequired, match="current numbered"):
        robot.contact_check("right", "release", **first)
    assert scene.step_count == before
    robot.contact_check("right", "release", **marks())
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
    assert "right" not in robot._precision_release_arms


@pytest.mark.parametrize("opening", [.70, 1.])
def test_ordinary_opening_must_finish_before_retreat(placement, monkeypatch, opening):
    robot, scene, marks = placement
    robot.contact_check("right", "release", **marks())
    # A supported load can delay the jaws. Stop them at .40 for the first call.
    original = scene.step

    def delayed(action):
        return original({**action, "right_ee_joint_state": [.40]})

    monkeypatch.setattr(scene, "step", delayed)
    assert robot.set_gripper("right", robot.OPEN, opening=opening).opening == pytest.approx(.40)
    before = scene.step_count
    hold = dict(hold=True)
    retreat = dict(xyz=np.add(robot.state().right.tcp_pos, [0, 0, .02]))
    direct = robot.preview_both(hold, retreat)
    check = robot.preview_routes([[dict(left=hold, right=retreat)]])["routes"][0]
    for preview in (direct, check):
        assert not preview["feasible"] and "measured opening" in preview["reason"]
    for attempt in (lambda: robot.move_to(arm="right", **retreat),
                    lambda: robot.move_both(hold, retreat), lambda: robot.home("right")):
        with pytest.raises(ValueError, match="measured opening"):
            attempt()
    assert before == scene.step_count
    monkeypatch.setattr(scene, "step", original)
    robot.wait(3)
    assert robot.state().right.gripper == pytest.approx(opening)
    assert robot.preview_both(hold, retreat)["feasible"]
    assert robot.move_both(hold, retreat).reached


def _delayed_flat_open(placement, monkeypatch, opening=1., stop=.40):
    robot, scene, marks = placement
    robot.contact_check("right", "release", **marks())
    original = scene.step
    with monkeypatch.context() as delay:
        delay.setattr(scene, "step", lambda action: original({**action, "right_ee_joint_state": [stop]}))
        result = robot.set_gripper("right", robot.OPEN, opening=opening)
        assert result.opening == pytest.approx(stop)
    sent = []

    def track(action):
        sent.append(action["right_ee_joint_state"][0])
        return original(action)

    monkeypatch.setattr(scene, "step", track)
    return sent


@pytest.mark.parametrize("opening, stop, followup", [
    (1., .40, "wait"), (None, .40, "observer"), (.70, .40, "observer"),
    (.42, .40, "wait"), (1., .98, "wait"),
])
def test_failed_flat_check_freezes_all_followup_frames(placement, monkeypatch, opening, stop, followup):
    robot, scene, marks = placement
    sent = _delayed_flat_open(placement, monkeypatch, opening, stop)
    before = scene.step_count
    args = marks()
    args["edges"] = {"near": [65, 130], "far": [80, 150]}
    with pytest.raises(ContactEvidenceRequired, match="Keep the grip"):
        robot.contact_check("right", "release", **args)
    assert scene.step_count == before and "right" not in robot._pending_open
    if followup == "wait":
        robot.wait(3)
    else:
        target = np.add(robot.state().left.tcp_pos, [0, 0, .04])
        assert robot.move_to(target, arm="left").reached
    assert sent and all(command == pytest.approx(stop) for command in sent)
    assert robot.state().right.gripper == pytest.approx(stop)
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN, opening=opening)
    assert scene.step_count == before
    robot.contact_check("right", "release", **marks())
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("mode", ["awaiting", "duplicate", "malformed", "new_target"])
def test_paused_setpoint_needs_new_evidence_even_for_an_immediate_retry(placement, monkeypatch, mode):
    robot, _, marks = placement
    sent = _delayed_flat_open(placement, monkeypatch, .70)
    if mode == "awaiting":
        assert robot.contact_check("right", "release")["status"] == "awaiting_evidence"
    elif mode == "new_target":
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
    else:
        args = marks()
        args["edges"]["far"] = args["edges"]["near"] if mode == "duplicate" else [[1], [2, 3]]
        with pytest.raises(ContactEvidenceRequired):
            robot.contact_check("right", "release", **args)
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN, opening=.70)
    with pytest.raises(ContactEvidenceRequired):
        robot.move_both(dict(hold=True), dict(gripper=robot.OPEN, opening=.70))
    assert not sent
    robot.wait(3)
    assert sent == pytest.approx([.40] * 3)
    robot.contact_check("right", "release", **marks())
    assert robot.set_gripper("right", robot.OPEN, opening=.70).opening == pytest.approx(.70)


def test_uninterrupted_ordinary_open_can_repeat_its_setpoint(placement, monkeypatch):
    robot, _, _ = placement
    _delayed_flat_open(placement, monkeypatch, .70)
    assert robot.set_gripper("right", robot.OPEN, opening=.70).opening == pytest.approx(.70)


def test_flat_release_expires_on_sim_motion_even_without_a_new_recorded_step(placement):
    robot, scene, marks = placement
    args = marks()
    robot.contact_check("right", "release", **args)
    scene.step_count += 1
    assert robot.state().step == args["step"]
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == 1


def test_flat_release_rechecks_measured_payload_region_at_dispatch(placement):
    robot, scene, marks = placement
    wrist = robot.state().right
    offset = [0., .1, 0.]
    centre = wrist.tcp_pos + kin.rot_from_quat(wrist.eef_quat) @ offset
    args = marks(centre=centre)
    with pytest.raises(ContactEvidenceRequired, match="near the working hand"):
        robot.contact_check("right", "release", **args)
    robot.payload("right", [.04, .04, .04], offset)
    assert robot.contact_check("right", "release", **args)["status"] == "ready"
    robot.clear_payload("right")
    with pytest.raises(ContactEvidenceRequired, match="near the working hand"):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == 0


@pytest.mark.parametrize("context", ["tip", "pairs", "slip", "insert", "preview"])
def test_flat_release_cannot_replace_fit_checks_even_without_motion(placement, context):
    robot, scene, marks = placement
    args = marks()
    robot.contact_check("right", "release", **args)
    if context == "preview":
        robot.insert([.3, -.2, .88], arm="right", direction=[0, 0, -1], depth=.01, preview=True)
    elif context == "insert":
        robot.contact_check("right", "insert")
    elif context == "slip":
        robot.held_tip("right", clear=True)
    else:
        views = {cam: robot.project([.18, 0, .8], cam) for cam in ("cam_head", "cam_right_wrist")}
        if context == "pairs":
            robot._backend.toolkit.state.on_delivery([dict(step=0, images=dict.fromkeys(views))])()
        pairs = ["near", "far"] if context == "pairs" else None
        assert robot.held_tip("right", views, step=0, required_pairs=pairs)["status"] == "measured"
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    with pytest.raises(ContactEvidenceRequired, match="precision fit") as exc:
        robot.contact_check("right", "release", **args)
    assert "flat_support=True" not in str(exc.value)
    assert scene.step_count == 0


def test_flat_release_cannot_authorize_moving_open_or_handoff(placement):
    robot, scene, marks = placement
    robot.contact_check("right", "release", **marks())
    with pytest.raises(ContactEvidenceRequired, match="opening in place"):
        robot.move_to([.25, -.15, .9], "right", robot.OPEN)
    robot.contact_check("right", "release", **marks())
    contact = dict(arm="left", obstacle="right_payload", body="gripper", start=0.)
    with pytest.raises(ContactEvidenceRequired, match="handoff"):
        robot.set_gripper("right", robot.OPEN, contact=contact)
    assert scene.step_count == 0
    assert robot.transfer("right", "close").reached
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired, match="handoff") as exc:
        robot.contact_check("right", "release", **marks())
    assert "flat_support=True" not in str(exc.value)
    with pytest.raises(ContactEvidenceRequired, match="Current contact evidence required"):
        robot.transfer("right", "release", evidence="receiver spans both faces", confirmed=True)
    assert scene.step_count == before
