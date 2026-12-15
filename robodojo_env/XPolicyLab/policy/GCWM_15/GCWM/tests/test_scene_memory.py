"""Public telemetry only. A proposed or predicted fit cannot give execution permission."""

import json
from types import SimpleNamespace

import pytest

from GCWM._backend import Ledger
from GCWM.grasp_review import changed_grasp
from GCWM.hosts import robodojo_native as native
from GCWM.hosts.robodojo_scene import validate_contact
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


@pytest.fixture
def robot(tmp_path):
    env = Scene([])
    host = native.NativeToolkit(env, Segmenter(env), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._ledger.set_context(cell=1)
    return robot


def call(log, tool, args, summary=None, *, n=None, ok=True, owners=None):
    rec = log.open(tool, args, stateful=n is not None, milestones=owners)
    rec.env_steps, rec.ok, rec.summary = n, ok, summary or {}
    log.commit(rec)
    return rec


def box(log, name="item", x=0.0):
    call(
        log,
        "scene",
        dict(op="protect", name=name, center=[x, 0.1, 0.8], size=[0.12, 0.08, 0.05], margin=0.002),
    )


def sight(x=0.0, **props):
    return dict(
        dict(
            found=True,
            center_xyz=[x, 0.1, 0.8],
            length_m=0.12,
            width_m=0.08,
            height_m=0.05,
            views=2,
            long_axis_deg=75,
        ),
        **props,
    )


def measure(log, name="item", x=0.0, **props):
    call(log, "locate", dict(text_prompt=name, camera="cam_head"), sight(x, **props))


def close(log, arm="right", mid=2, name="item"):
    call(
        log,
        "grip",
        dict(arm=arm, gripper=1, contact=dict(arm=arm, body="gripper", obstacle=name, start=0)),
        dict(holding=True, step=1, arms={arm: dict(opening=0.42)}),
        n=4,
        owners={arm: mid},
    )


def test_snapshots_and_decisions_are_causal(robot):
    robot.protect("part", [0.0, 0.1, 0.8], [0.12, 0.08, 0.05])
    old = robot.memory("part")
    old["facts"]["proxy/part"]["center"][0] = 99
    assert robot.memory("part")["facts"]["proxy/part"]["center"][0] == 0.0
    robot.protect("part", [0.1, 0.1, 0.8], [0.12, 0.08, 0.05])
    historic = robot.memory("part", snapshot_id=old["snapshot_id"])
    assert historic["facts"]["proxy/part"]["center"][0] == 0.0
    assert robot.memory("part", snapshot_id="v0")["facts"] == {}
    with pytest.raises(ValueError):
        robot.memory("part", snapshot_id="v1", proxies=["part"])
    with pytest.raises(ValueError):
        robot.memory("part", snapshot_id="v999")
    call(robot._ledger, "preview_both", {})
    archive = json.loads(json.dumps(robot._ledger.memory.archive()))
    d = archive["decisions"][-1]
    relation = historic["facts"]["proxy/part"]["relation_id"]
    assert relation not in d["inputs"]
    assert d["historical_reads"] == [dict(snapshot_id="v1", relation_id=relation)]
    assert d["snapshot_id"] == "v2"
    assert archive["events"][-1]["t_obs"] <= archive["snapshots"][-1]["t_commit"] <= d["t_decision"]


def test_explicit_proxy_and_custom_fit_are_advisory(robot):
    robot.protect("rim", [0.0, 0.1, 0.8], [0.12, 0.08, 0.05])
    before = robot.scene()
    step = robot.state().step
    r = robot.memory(
        "vessel",
        proxies=["rim"],
        center_xyz=[0.04, 0.1, 0.8],
        error_mm=3,
        step=step,
        cameras=["cam_head"],
    )
    assert r["facts"]["owner/rim"]["status"] == "declared"
    assert "proxy/rim" in r["facts"]
    assert r["facts"]["candidate/" + r["object_id"]]["status"] == "candidate"
    assert robot.scene() == before and not robot._ledger.memory.guards
    assert robot._backend.env_steps() == 0


@pytest.mark.parametrize(
    "args",
    [
        dict(proxies=["unknown"]),
        dict(cameras=["cam_head"]),
        dict(step=0, center_xyz=[0.0, 0.0, 0.8], cameras=["invisible"]),
        dict(step=8, center_xyz=[0.0, 0.0, 0.8], cameras=["cam_head"]),
        dict(step=0, center_xyz=[0.0, 0.0, float("nan")], cameras=["cam_head"]),
        dict(step=0, center_xyz=[0.0, 0.0, 0.8], cameras=["cam_head"], error_mm=-0.2),
    ],
)
def test_invalid_fit_does_not_change_scene(robot, args):
    with pytest.raises(ValueError):
        robot.memory("part", **args)
    assert robot.memory("part")["object_id"] is None


def test_stale_proxy_protected_for_execution_and_preview(robot):
    host = robot._backend.toolkit
    robot.protect("item", [0.0, 0.1, 0.8], [0.12, 0.08, 0.05], 0.002)
    baseline = robot.scene()
    version = robot._ledger.preview_history.geometry_version
    host._tools["locate"] = lambda **kw: sight(0.08)
    robot.locate("item")
    assert robot._ledger.preview_history.geometry_version == version + 1
    assert robot.memory("item")["facts"]["guard/item"]["center"][0] == 0.08
    assert robot.scene() == baseline
    seen = []

    def inspect(scene, **kw):
        assert scene["obstacles"]["item"] == baseline["obstacles"]["item"]
        assert scene["obstacles"]["recheck:item"]["center"][0] == 0.08
        with pytest.raises(ValueError, match="Reconcile"):
            validate_contact(
                scene, dict(arm="left", body="gripper", obstacle="recheck:item", start=0)
            )
        seen.append(True)
        raise ValueError("deliberate failure")

    for tool in ("move_both", "preview_both", "preview_routes", "preview_transport"):
        host._tools[tool] = inspect
        assert "deliberate failure" in host.execute_tool(tool, {})["error"]
        assert robot.scene() == baseline
    assert len(seen) == 4 and robot._backend.env_steps() == 0
    robot.protect("item", [0.08, 0.1, 0.8], [0.12, 0.08, 0.05], 0.002)
    assert not robot._ledger.memory.guards
    assert "guard/item" not in robot.memory("item")["facts"]


@pytest.mark.parametrize(
    "props",
    [
        dict(views=1),
        dict(found=False),
        dict(geometry_error="occluded"),
        dict(height_guess="table"),
        dict(length_m=0.3),
        dict(center_xyz=[0.6, 0.1, 0.8]),
    ],
)
def test_weak_or_incompatible_locate_does_not_create_obstacles(props):
    log = Ledger()
    box(log)
    measure(log, x=0.03, **props)
    assert not log.memory.guards


def test_ambiguous_parts_never_merge_and_explicit_binding_wins():
    log = Ledger()
    for name in ("a", "b"):
        box(log, name)
        call(log, "scene", dict(op="unprotect", name=name))
    for index in range(3):
        call(
            log,
            "scene",
            dict(
                op="protect",
                name=str(index),
                center=[(index - 1) * 0.04, 0.1, 0.8],
                size=[0.04, 0.08, 0.05],
            ),
        )
    log.memory.register("a", ["1"], None, None, (), None)
    call(log, "preview_routes", {})
    assert log.memory.owners["1"] == log.memory.entities["a"]
    assert log.memory.owners["2"] == log.memory.entities["2"]
    assert not log.memory._inferred


def test_contact_invalidates_nearby_detection_without_aliasing():
    log = Ledger()
    measure(log, "bright piece", 0.005)
    measure(log, "other", 0.25)
    box(log)
    close(log)
    r = log.memory.read("bright piece")
    assert r["facts"]["position/" + r["object_id"]]["status"] == "needs_review"
    assert r["object_id"] != log.memory.owners["item"]
    other = log.memory.read("other")
    assert other["facts"]["position/" + other["object_id"]]["status"] == "measured"


def test_alert_on_stationary_arm_preserves_owner_and_rejects_interrupted_close():
    log = Ledger()
    box(log)
    close(log, mid=8)
    call(log, "scene", dict(op="payload", arm="right", size=[0.12, 0.08, 0.05]))
    measure(log)
    log.preview_plan = lambda: dict(milestone_id=9)
    call(
        log,
        "grip",
        dict(gripper=1, arm="left"),
        dict(
            step=2,
            blocked=True,
            holding=None,
            arms={"left": {"opening": 0.95}},
            grasp_alerts={"right": dict(kind="visual_shift")},
        ),
        n=3,
    )
    facts = log.memory.read("item")["facts"]
    assert facts["holds/right"]["status"] == facts["load/right"]["status"] == "needs_review"
    assert log.memory.pose_risk(8)["step"] == 2 and not log.memory.pose_risk(9)
    assert "left" not in log.memory._holds
    review = changed_grasp(SimpleNamespace(records=[{}, {}, {}]), log.records, 2, {})
    assert review.starts == {"right": 1}
    log.memory.loss("right", 2)
    assert "holds/right" not in log.memory.read("item")["facts"]


def test_same_close_keeps_cycle_until_observed_full_release():
    log = Ledger()
    box(log)
    close(log)
    call(log, "move_pose", dict(arm="right", gripper=1, xyz=[0.1, 0.1, 0.9]), dict(step=2), n=3)
    call(log, "grip", dict(arm="right", gripper=-1), dict(step=3, blocked=True, steps_used=0), n=0)
    hold = log.memory.read("item")["facts"]["holds/right"]
    assert hold["cycle"] == 1 and hold["status"] == "assumed"
    assert log.memory.step == 3 and log.memory.physical_epoch == 2
    call(log, "grip", dict(arm="right", gripper=-1), dict(step=4, opening=0.41), n=1)
    assert log.memory.read("item")["facts"]["holds/right"]["status"] == "releasing"
    call(log, "wait", {}, dict(step=5, arms={"right": dict(opening=0.996)}), n=4)
    assert "holds/right" not in log.memory.read("item")["facts"]


def test_handoff_and_missing_result_preserve_identity():
    log = Ledger()
    box(log)
    close(log)
    call(
        log,
        "move_both",
        dict(
            left=dict(gripper=1),
            right=dict(hold=True),
            handoff=dict(stage="close", receiver="left"),
        ),
        dict(step=2, arms={"left": {"holding": True}}),
        n=3,
    )
    f = log.memory.read("item")["facts"]
    assert f["holds/right"]["cycle"] != f["holds/left"]["cycle"]
    call(
        log,
        "move_both",
        dict(
            right=dict(gripper=-1),
            left=dict(hold=True),
            handoff=dict(stage="release", receiver="left"),
        ),
        dict(step=3, arms={"right": {"opening": 1.0}}),
        n=2,
    )
    call(log, "wait", {}, ok=False, n=1)
    f = log.memory.read("item")["facts"]
    assert "holds/right" not in f and f["holds/left"]["status"] == "needs_review"


@pytest.mark.parametrize("tool,arm", [("insert", "right"), ("home", "right"), ("home", "both")])
def test_non_xyz_motion_invalidates_only_repositioned_holds(tool, arm):
    log = Ledger()
    for a, x in [("right", 0.2), ("left", -0.2)]:
        box(log, a, x)
        close(log, a, name=a)
        measure(log, a, x)
    call(log, tool, dict(arm=arm), dict(step=3), n=3)
    for a in ["right", "left"]:
        r = log.memory.read(a)
        assert r["facts"]["position/" + r["object_id"]]["status"] == (
            "needs_review" if a == arm or arm == "both" else "measured"
        )


def test_slide_proxy_matches_visual_update_and_keeps_old_snapshot():
    log = Ledger()
    box(log)
    log.memory.register("piece", ["item"], None, None, (), None)
    slide = dict(
        object="item",
        status="followed",
        center=[0.02, 0.1, 0.8],
        size=[0.13, 0.09, 0.05],
        yaw_deg=5.0,
    )
    call(log, "move_pose", dict(arm="left"), dict(step=1, slide=slide), n=5)
    r = log.memory.read("piece")
    assert r["facts"]["position/" + r["object_id"]]["center"] == slide["center"]
    assert r["facts"]["proxy/item"]["size"] == slide["size"]
    assert log.memory.read("piece", "v2")["facts"]["proxy/item"]["center"][0] == 0.0


def test_transport_rejects_boolean_gap(robot):
    with pytest.raises(ValueError, match="gap_mm"):
        robot.preview_transport("item", "left", gap_mm=True, approach=[], carry=[], retreat=[])


@pytest.mark.parametrize("ops", ["PL", "LP", "PLRP", "PLCPP"])
def test_protection_is_independent_of_write_order(robot, ops):
    host = robot._backend.toolkit
    host._tools["locate"] = lambda **kw: sight(center_xyz=[0.23, -0.14, 0.83], width_m=0.024)
    for op in ops:
        if op == "L":
            robot.locate("part")
        elif op == "R":
            robot.unprotect("part")
        else:
            robot.protect(
                "part", [0.23, -0.14 if op == "C" else -0.24, 0.83], [0.12, 0.024, 0.05], 0.001
            )
    goal = dict(left=dict(hold=True), right=dict(xyz=[0.23, -0.14, 0.83], pitch=90, yaw=0))
    assert robot.preview_both(**goal)["collision"]["obstacle"] == "recheck:part"
    assert robot.move_both(**goal).steps_used == 0
    assert robot._backend.env_steps() == 0


@pytest.mark.parametrize("source", ["measured", "fit"])
def test_edge_conflict_compares_identical_path_and_stops_before_stepping(robot, source):
    host = robot._backend.toolkit
    center = [0.23, -0.057, 0.83]
    goal = dict(left=dict(hold=True), right=dict(xyz=[0.23, -0.14, 0.83], pitch=90, yaw=0))
    robot.protect("part", [0.23, -0.04, 0.83], [0.13, 0.125, 0.05], 0.001)
    before = robot.scene()
    assert robot.preview_both(**goal)["feasible"]
    revision = robot._ledger.preview_history.geometry_version
    if source == "measured":
        host._tools["locate"] = lambda **kw: sight(center_xyz=center, length_m=0.13, width_m=0.125)
        robot.locate("part")
    else:
        robot.memory(
            "part",
            center_xyz=center,
            cameras=["cam_head", "cam_left_wrist"],
            error_mm=1.0,
            step=robot.state().step,
        )
    assert robot._ledger.preview_history.geometry_version == revision + 1
    assert not robot._ledger.memory.guards
    safe = dict(goal, right=dict(goal["right"], xyz=[0.23, -0.14, 0.94]))
    assert robot.preview_both(**safe)["feasible"]
    row = robot.preview_routes([[goal]])["routes"][0]
    assert not row["feasible"] and row["collision"]["requires_remeasurement"]
    assert "Recheck" in row["reason"]
    assert robot.move_both(**goal).steps_used == 0
    assert robot._backend.env_steps() == 0 and robot.scene() == before
    robot.protect("part", center, [0.13, 0.125, 0.05], 0.001)
    assert "boundary/part" not in robot.memory("part")["facts"]
    assert not robot.preview_both(**goal)["feasible"]


@pytest.mark.parametrize(
    "cams,error",
    [
        (["cam_head"], 0.5),
        (["cam_head", "cam_head"], 1.0),
        (["cam_head", "cam_right_wrist"], None),
        (["cam_head", "cam_right_wrist"], 20.0),
    ],
)
def test_uncertain_candidates_do_not_change_collision_geometry(robot, cams, error):
    robot.protect("part", [0.23, -0.04, 0.83], [0.13, 0.125, 0.05], 0.001)
    revision = robot._ledger.preview_history.geometry_version
    robot.memory("part", center_xyz=[0.23, -0.057, 0.83], cameras=cams, error_mm=error, step=0)
    assert robot._ledger.preview_history.geometry_version == revision
    assert "boundary/part" not in robot.memory("part")["facts"]


def test_pose_risk_follows_grasped_entity_not_stationary_arm_or_similar_label():
    log = Ledger()
    box(log)
    box(log, "item2", 0.2)
    close(log, mid=1)
    log.preview_plan = lambda: dict(milestone_id=3)
    call(
        log,
        "move_both",
        dict(right={"hold": True}, left=dict(xyz=[0.25, 0, 0.8])),
        dict(step=2, grasp_alerts={"right": dict(kind="visual_shift")}),
        n=4,
    )
    risk = log.memory.pose_risk(1)
    assert risk["entity"] == log.memory.owners["item"]
    assert risk["source_milestone"] == 1
    assert log.memory.pose_risk(3) is None
    assert log.memory.pose_risk(4, target="item2") is None
    assert log.memory.pose_risk(4, target="item") == risk
    call(
        log,
        "move_pose",
        dict(arm="right", xyz=[0.1, 0.2, 0.9]),
        dict(step=3),
        n=3,
        owners={"right": 8},
    )
    assert log.memory.pose_risk(8) == log.memory.pose_risk(1) == risk
    assert log.memory.pose_risk(3) is None


def test_grip_loss_risk_survives_unprotect_and_regrasp():
    log = Ledger()
    box(log)
    close(log, mid=1)
    call(log, "scene", dict(op="unprotect", name="item"))
    log.memory.loss("right", 1)
    before = log.memory.pose_risk(1)
    box(log)
    close(log, arm="left", mid=8)
    assert log.memory.pose_risk(8) == before and before["source_milestone"] == 1


def test_inconclusive_view_cannot_erase_bounds_but_real_contact_invalidates_them():
    log = Ledger()
    measure(log, x=0.09)
    measure(log, found=False, center_xyz=None)
    box(log)
    assert "item" in log.memory.guards
    assert log.memory.read("item")["facts"]["position/O1"]["status"] == "unconfirmed"
    close(log)
    call(log, "grip", dict(arm="right", gripper=-1), dict(step=2, opening=1.0), n=2)
    box(log)
    assert "item" not in log.memory.guards


def test_slide_observation_syncs_the_live_box_without_a_second_guard(robot):
    from .test_slide_motion import _segment, _setup

    _setup(robot)
    host = robot._backend.toolkit
    host._tools["locate"] = lambda **kw: dict(
        found=True,
        views=2,
        text_prompt="panel",
        center_xyz=[0.2, -0.216, 0.785],
        height_m=0.04,
        length_m=0.64,
        width_m=0.04,
        long_axis_deg=0.0,
    )
    robot.locate("panel")
    assert not robot._ledger.memory.guards
    assert robot.move_both(**_segment(-0.25)).reached
    robot.locate("panel")
    assert robot.memory("panel")["facts"]["proxy/panel"]["center"][1] == pytest.approx(-0.216)
    assert not robot._ledger.memory.guards
    assert robot.move_both(**_segment(-0.2)).reached


def test_late_or_replayed_observation_cannot_reinstate_a_pose():
    log = Ledger()
    box(log)
    late = log.open("locate", dict(text_prompt="item"), stateful=False)
    close(log)
    measure(log, x=0.001)
    latest = log.memory.read("item")
    late.summary, late.ok = sight(0.045), True
    log.commit(late)
    archive = log.memory.archive()
    assert archive["events"][-1]["kind"] == "late_locate"
    assert archive["events"][-1]["source_step"] == 0
    assert archive["events"][-1]["t_obs"] <= archive["events"][-2]["t_obs"]
    assert log.memory.read("item")["facts"] == latest["facts"]
    assert not log.memory.guards
    snapshot = log.memory.version
    log.memory.commit(late, 1)
    assert log.memory.version == snapshot


def test_memory_watch_closure_without_payload_and_skip_deliberate_open():
    from GCWM.hosts import robodojo_tools as tools

    from .test_retention_watch import _carry

    log = Ledger()
    close(log)
    prim = _carry(loss=2)
    prim._scene_memory = log.memory
    out = tools.wait(prim, 30)
    assert out["steps_used"] == 2 and out["grasp_alerts"]["right"]["kind"] == "gap_collapse"
    prim = _carry()
    prim._scene_memory = log.memory
    opened = tools.grip(prim, "right", -1)
    assert not opened.get("grasp_alerts")
    call(log, "grip", dict(arm="right", gripper=-1), dict(step=2, opening=0.4), n=1)
    assert not log.memory.watched_arms()


def test_real_ik_stale_obstacle_blocks_both_paths_without_motion(robot):
    host = robot._backend.toolkit
    goal = dict(left=dict(hold=True), right=dict(xyz=[0.23, -0.14, 0.83], pitch=90, yaw=0))
    robot.protect("part", [0.23, -0.24, 0.83], [0.12, 0.024, 0.05], 0.001)
    assert robot.preview_both(**goal)["feasible"]
    host._tools["locate"] = lambda **kw: sight(center_xyz=[0.23, -0.14, 0.83], width_m=0.024)
    robot.locate("part")
    result = robot.preview_both(**goal)
    assert not result["feasible"] and result["collision"]["obstacle"] == "recheck:part"
    assert robot.move_both(**goal).steps_used == 0
    assert robot._backend.env_steps() == 0
    assert list(robot.scene()["obstacles"]) == ["part"]
