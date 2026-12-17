"""Closed-loop Lite feedback without a model, benchmark state or motion replay."""

from types import SimpleNamespace

import pytest

from GCWM._backend import Ledger
from GCWM.arms import ArmToolkit
from GCWM.hosts.robodojo_cell import Cell
from GCWM.placement import check_spacing
from GCWM.play import play_episode

from .test_distance_review import gap
from .test_flat_release import placement  # noqa: F401
from .test_lite_review import _actor, _only_actor
from .test_scene_play import _Loopback


TASK = "Place the rod and tube beside the base with 1.5-5.5 cm edge gaps. Cap behind it with a 2-6 cm edge gap."
ITEM = dict(id=2, target="Tube centered right of base", refs=["O1", "O2"], status="active")


def _ledger():
    ledger = Ledger()
    graph = ledger.memory
    graph.lite_mode = True
    graph.declare(["tube", "base", "rod"])
    graph.sync_plan(dict(milestones=[ITEM], next_id=2))
    return ledger


def _measure(ledger, goal=2, source=None, **changes):
    record = ledger.open("approach_gap", dict(source=source, goal_id=goal), stateful=False)
    record.summary = gap(**changes)
    record.ok = True
    ledger.commit(record)


@pytest.mark.parametrize("bad", [
    dict(status="unknown"), dict(error_m=.025), dict(gap_m=.00573),
    dict(gap_m=.020, error_m=.005), dict(max_reprojection_error_px=14.68),
    dict(goal=1), dict(step=6), dict(source="insert"), dict(source="projection"),
    dict(direction=[0, 0, 1]),
])
def test_lite_spacing_needs_a_current_in_bounds_pair(bad):
    ledger = _ledger()
    _measure(ledger, **bad)
    refusal = check_spacing(ledger, ITEM, TASK, 7)
    assert "approach_gap" in refusal["next_check"] and "1.5-5.5 cm" in refusal["next_check"]


def test_lite_spacing_is_scoped_and_reuses_only_this_goal():
    ledger = _ledger()
    assert check_spacing(ledger, dict(ITEM, target="Return hands home"), TASK, 7) is None
    assert check_spacing(ledger, dict(ITEM, target="Tube right of base before release"), TASK, 7) is None
    both = dict(ITEM, target="Tube right of base before release and after release")
    assert "reason" in check_spacing(ledger, both, TASK, 7)
    assert check_spacing(ledger, dict(ITEM, target="Move the 2-6 cm long rod"), TASK, 7) is None
    _measure(ledger)
    _measure(ledger, goal=1, gap_m=.09)
    ledger.memory.sync_plan(dict(milestones=[ITEM], next_id=None))
    check, = check_spacing(ledger, ITEM, TASK, 7)["distances"]
    assert (check["min_m"], check["max_m"], check["ref"]) == (.015, .055, "a0")
    assert "ref" not in ledger.records[0].summary
    _measure(ledger, status="unknown")
    assert "reason" in check_spacing(ledger, ITEM, TASK, 7)


def test_pre_release_or_pre_motion_gap_cannot_certify_placement():
    ledger = _ledger()
    _measure(ledger)
    hold = dict(entity="O1", status="assumed", closure_stop=True)
    ledger.memory._holds["left"] = hold
    assert "held" in check_spacing(ledger, ITEM, TASK, 7)["reason"]
    hold["entity"] = "O3"
    assert "distances" in check_spacing(ledger, ITEM, TASK, 7)
    ledger.open("wait", {}, stateful=True)
    assert "reason" in check_spacing(ledger, ITEM, TASK, 7)


def test_lite_spacing_requires_independent_marks_for_joint_goal():
    ledger = _ledger()
    _measure(ledger)
    item = dict(ITEM, target="Rod and tube beside base with 1.5-5.5 cm edge gaps")
    assert "reason" in check_spacing(ledger, item, TASK, 7)
    _measure(ledger, gap_m=.028)
    assert len(check_spacing(ledger, item, TASK, 7)["distances"]) == 2


@pytest.mark.parametrize("claim", ["p.mark(1,'completed',note='Looks fine')",
                                   "harness.Verify().check(1,ok=True,evidence='Looks fine')"])
def test_lite_unmeasured_spacing_keeps_goal_pending_and_guides_actor(tmp_path, claim):
    feedback = []
    turns = [
        ("python", {"code": (
            "import harness\np=harness.Plan()\n"
            "o=robo.objects(['bar','base'])\n"
            "p.add_milestone(target='Bar beside base with a 2-6 cm edge gap',refs=list(o.values()))\n"
            "p.set_next(1)\n" + claim
        )}),
        ("finish", {"status": "success", "summary": "looks good"}),
        ("give_up", {"reason": "No usable images"}),
    ]
    result = play_episode(
        Cell(suite="arx_x5", task="local", seed=0, max_episode_steps=40), tmp_path,
        model="actor", base_url="offline", api_key_env="GCWM_TEST_UNUSED",
        budget_s=30, max_turns=3, max_attempts=1, feedback="pure",
        boot_options={"env_only": True, "bridge": _Loopback(), "audit_dir": ""},
        openai_options=_actor(turns, feedback),
    )
    _only_actor(result["generation"], len(turns))
    assert feedback[1]["pending_milestones"] == [1]
    assert "approach_gap" in str(feedback[0])


def test_lite_measurement_reuses_only_the_host_result(tmp_path, monkeypatch):
    from GCWM import measurements
    from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    monkeypatch.setattr(RobodojoOfficialColourRobot, "_view", lambda *args: object())
    monkeypatch.setattr(measurements, "measure_gap", lambda *a, **kw: gap(step=0))
    feedback = []
    turns = [
        ("python", {"code": (
            "import harness\np=harness.Plan()\n"
            "o=robo.objects(['bar','base'])\n"
            "p.add_milestone(target='Bar beside base with a 2-6 cm edge gap',refs=list(o.values()))\n"
            "p.set_next(1)\n"
            "m=robo.approach_gap({'cam_head':[[120,130],[160,130]],"
            "'cam_left_wrist':[[200,300],[300,300]]},[0,1,0],step=0)\n"
            "m['gap_m']=.5\np.mark(1,'completed',note='Released, position checked')"
        )}),
        ("finish", {"status": "success", "summary": "Placed"}),
    ]
    result = play_episode(
        Cell(suite="arx_x5", task="local", seed=0, max_episode_steps=40), tmp_path,
        model="actor", base_url="offline", api_key_env="GCWM_TEST_UNUSED",
        budget_s=30, max_turns=2, max_attempts=1, feedback="pure",
        boot_options={"env_only": True, "bridge": _Loopback(), "audit_dir": ""},
        openai_options=_actor(turns, feedback),
    )
    _only_actor(result["generation"], 2)
    assert result["finish"]["status"] == "success", feedback
    assert '"gap_m": 0.03585' in (tmp_path / "milestones/checks.jsonl").read_text("utf8")


@pytest.mark.parametrize("delta,status", [((0, 0), "confirmed"), ((0, .015), "contradicted")])
def test_visible_release_motion_is_independent_of_the_command(delta, status):
    from GCWM.placement import footprint_motion
    from .test_slide_observation import BOX, _image

    wrist = SimpleNamespace(tcp_pos=BOX["center"], eef_quat=(1, 0, 0, 0))
    load = dict(BOX, offset=[0, 0, 0])
    result = footprint_motion([_image(), _image(delta)], None, wrist, load)
    assert result["status"] == status
    assert result["shift_mm"] == pytest.approx(1000 * delta[1], abs=1)
    assert footprint_motion([_image(), _image(extent=.2)], None, wrist, load)["status"] == "uncertain"


@pytest.mark.parametrize("status", ["confirmed", "contradicted", "uncertain"])
def test_release_interrupts_only_on_a_visible_contradiction(placement, tmp_path, monkeypatch, status):
    robot, _, _ = placement
    robot._lite_mode = True
    mem = robot._ledger.memory
    mem.lite_mode = True
    robot.objects(["tube", "base"])
    mem.sync_plan(dict(milestones=[ITEM], next_id=2))
    robot.state()
    mem._start_grasp({}, "right", "O1", 2, True, .3)
    robot.payload("right", [.04, .05, .03])
    monkeypatch.setattr("GCWM.placement._changed_wrist", lambda *a: dict(status=status))
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    reply = toolkit.execute_tool("python", {"code": "robo.set_gripper('right',robo.OPEN)\nrobo.wait(2)"})
    motions = [r for r in robot._ledger.records if r.stateful]
    assert len(motions) == (1 if status == "contradicted" else 2)
    fact = mem._facts["outcome/O1/release_footprint_stable"]
    assert fact["status"] == status and fact["from_step"] == 0 and fact["step"] == 1
    assert fact["cycle"] == 1 and fact["arm"] == "right"
    assert "holds/right" not in mem._facts
    updates = reply.result.get("scene_memory", {}).get("updates", [])
    assert any(note.get("effect") == fact["effect"] for note in updates) == (status == "contradicted")
    if status == "contradicted":
        assert mem.pose_risk(2)["reason"] == "visible motion during release"


@pytest.mark.parametrize("measurement", [dict(reason="No usable view."), dict(shift_mm=4., yaw_deg=1.)])
def test_partial_open_archives_every_view_but_only_reports_measured_motion(measurement):
    ledger = _ledger()
    mem = ledger.memory
    mem._start_grasp({}, "left", "O1", 2, True, .3)
    for step in (1, 2):
        ledger.set_context(cell=step)
        record = ledger.open("grip", dict(arm="left", gripper=-1), stateful=True)
        observation = dict(entity="O1", cycle=1, from_step=0, status="uncertain", **measurement)
        record.summary = dict(step=step, opening=.3 + .1 * step, holding=False,
                              release_observation={"left": observation})
        record.ok, record.env_steps = True, 1
        ledger.commit(record)
        fact = mem.read("O1")["facts"]["outcome/O1/release_footprint_stable"]
        assert fact["step"] == step and fact["status"] == "uncertain" and "next" not in fact
        assert mem.release_in_progress("left") and not mem.unladen_for_review()
        if "shift_mm" in measurement:
            note, = mem.notice()["updates"]
            assert note["shift_mm"] == 4. and "next" not in note
        else:
            assert mem.notice() is None


def test_motion_expires_only_the_affected_seat_hint_in_the_same_cell():
    ledger = _ledger()
    mem = ledger.memory
    ledger.set_context(cell=1)
    for arm, oid in (("left", "O1"), ("right", "O2")):
        mem._start_grasp({}, arm, oid, 2, True, .3)
        check = ledger.open("contact_check", dict(arm=arm), stateful=False)
        check.summary = dict(arm=arm, purpose="release", step=0, status="ready",
                             seat=dict(status="uncertain", next="Check the support."))
        check.ok = True
        ledger.commit(check)
    before = mem.version
    for steps in (0, 1):
        grip = ledger.open("grip", dict(arm="left", gripper=-1), stateful=True)
        grip.summary = dict(step=steps, opening=.4, holding=False)
        grip.ok, grip.env_steps = True, steps
        ledger.commit(grip)
        arms = {note["arm"] for note in mem.notice()["updates"]}
        assert arms == ({"right"} if steps else {"left", "right"})
    assert "outcome/O1/seated" not in mem.read("O1")["facts"]
    assert "outcome/O1/seated" in mem.read("O1", before)["facts"]


def test_slide_and_seat_results_have_separate_scopes():
    ledger = _ledger()
    mem = ledger.memory
    r = ledger.open("move_both", {}, stateful=True)
    r.ok, r.env_steps = True, 1
    r.summary = dict(step=1, slide=dict(object="tube", status="drift"))
    ledger.commit(r)
    assert mem._facts["outcome/O1/slide_followed"]["status"] == "contradicted"
    mem._start_grasp({}, "left", "O2", 2, True, .4)
    r = ledger.open("contact_check", dict(arm="left"), stateful=False)
    r.summary = dict(arm="left", purpose="release", step=1, status="ready",
                     seat=dict(status="uncertain", next="Check while easing open."))
    r.ok = True
    ledger.commit(r)
    assert mem._facts["outcome/O2/seated"]["status"] == "uncertain"
    assert "Check while easing" in str(mem.notice())


def test_second_pickup_is_advisory_and_refers_to_loaded_hand():
    ledger = _ledger()
    mem = ledger.memory
    mem.boxes["tube"] = {}
    mem._start_grasp({}, "left", "O3", 2, True, .4)
    record = ledger.open("grasp_check", dict(arm="right"), stateful=False)
    record.ok = True
    record.summary = dict(arm="right", step=0, status="ready")
    ledger.commit(record)
    assert "left already carries O3" in str(mem.notice())
    assert not ledger.motion_pause


def test_release_watch_keeps_the_original_reference_through_wait(placement, monkeypatch):
    from dataclasses import replace
    from GCWM.placement import watch_release

    robot, _, _ = placement
    start = robot.state()
    mem = robot._ledger.memory
    mem._start_grasp({}, "right", "O1", 2, True, .3)
    mem._facts["load/right"] = dict(status="estimated", cycle=1)
    monkeypatch.setattr("GCWM.placement._changed_wrist", lambda *a: dict(status="uncertain"))
    robot._last_state = replace(start, step=1, right=replace(start.right, gripper=1.))
    open_call = SimpleNamespace(kwargs={}, summary={})
    watch_release(robot, start, open_call, {"right": {"gripper": robot.OPEN}})
    mem._holds.clear()
    wait = SimpleNamespace(kwargs={}, summary={})
    opened = robot._last_state
    robot._last_state = replace(opened, step=2)
    watch_release(robot, opened, wait, {})
    assert not wait.summary
    before = robot._last_state
    exit_call = SimpleNamespace(kwargs={}, summary={})
    x, y, z = before.right.tcp_pos
    moved = replace(before.right, tcp_pos=(x, y, z+.03))
    robot._last_state = replace(before, step=3, right=moved)
    watch_release(robot, before, exit_call, {"right": {"xyz": moved.tcp_pos}})
    assert exit_call.summary["release_observation"]["right"]["from_step"] == 0
    assert not robot._release_views


@pytest.mark.parametrize("shift,masked,detected", [(0, False, False), (5, False, False),
                                                    (40, False, True), (40, True, False)])
def test_release_wrist_masks_fingers_and_requires_large_contour_change(shift, masked, detected,
                                                                      monkeypatch):
    import numpy as np
    from GCWM.hosts import robodojo_kinematics as kin
    from GCWM.hosts import robodojo_sight as sight
    from GCWM.placement import _changed_wrist

    pytest.importorskip("cv2")
    monkeypatch.setattr(sight, "robot_pixels", lambda *a, **k: np.full(sight.IMAGE_SHAPE, masked))
    wrist = SimpleNamespace(tcp_pos=(kin.TCP_OFFSET, 0., 0.), eef_quat=(1., 0., 0., 0.))
    state = {"right_ee_pose": (0., 0., 0., 1., 0., 0., 0.)}
    frames = []
    for offset in (0, shift):
        image = np.zeros((*sight.IMAGE_SHAPE, 3), np.uint8)
        image[100:380, 290 + offset:320 + offset] = 220
        frames.append({"cam_right_wrist": image})
    load = dict(offset=[0., 0., 0.], size=[.02, .08, .14])
    result = _changed_wrist(frames, [state, state], "right", wrist, wrist, load)
    assert bool(result) == detected
