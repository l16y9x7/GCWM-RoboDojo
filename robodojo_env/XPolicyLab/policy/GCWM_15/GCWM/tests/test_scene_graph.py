"""Object identity, physical events and milestone goals must stay separate."""

import pytest

from GCWM._backend import Ledger

from .test_preview_history import blocked, waypoint
from .test_scene_memory import box, call, close, measure
from .test_scene_memory import robot as _robot

robot = _robot


@pytest.fixture
def graph():
    log = Ledger()
    log.set_context(cell=1)
    memory = log.memory
    memory.declare(["long item", "stand", "short item"], aliases={"handle bar": "O1"})
    memory.sync_plan(
        dict(
            next_id=1,
            milestones=[
                dict(id=1, status="active", target="mount", refs=[("O1", "on", "stand")]),
                dict(id=2, status="active", target="move", refs=["short item"]),
            ],
        )
    )
    return log


def test_catalog_feedback_accumulates_new_names_without_consuming_alerts(graph):
    m = graph.memory
    initial = m.notice()
    assert initial["objects"] == {"long item": "O1", "stand": "O2", "short item": "O3"}
    assert initial["aliases"] == {"handle bar": "O1"}
    m.declare(["spare"], aliases={"piece": "O4"})
    assert "spare" not in initial["objects"] and "piece" not in initial["aliases"]
    graph.set_context(cell=2)
    m.declare(["long_item", "short-item"])
    m.declare(aliases={"piece": "O4"})
    assert m.notice() is None
    m.declare("another")
    m.declare(["last"], aliases={"other": "O5"})
    with pytest.raises(ValueError):
        m.declare("extra", aliases={"piece": "extra"})
    m._notices.update({str(i): {"test": i} for i in range(4)})
    note = m.notice()
    assert note["objects"] == {"another": "O5", "last": "O6"}
    assert note["aliases"] == {"other": "O5"}
    assert note["updates"] == [{"test": i} for i in range(3)]
    graph.set_context(cell=3)
    assert m.notice() is None and "extra" not in m.entities
    assert m.declare()["last"] == "O6" and m.notice() is None
    m.declare(aliases={"bar": "O1"})
    assert m.notice() == {"snapshot_id": m.version, "aliases": {"bar": "O1"}}


def _partial_release(graph, arm):
    box(graph, "O1/edge")
    box(graph, "O2", x=0.3)
    close(graph, arm, mid=1, name="O1/edge")
    call(graph, "scene", dict(op="unprotect", name="O1/edge"))
    call(graph, "scene", dict(op="payload", arm=arm, size=[.03, .04, .1], offset=[0, 0, .02]))
    call(graph, "grip", dict(arm=arm, gripper=-1), dict(step=2, holding=False, opening=.66), n=7)
    return dict(arm=arm, body="payload", obstacle="O2", start=0)


@pytest.mark.parametrize("arm,other", [("left", "right"), ("right", "left")])
@pytest.mark.parametrize("dual", [True, False])
def test_reclose_keeps_subject_not_payload_obstacle_and_expires_old_fit(graph, arm, other, dual):
    m = graph.memory
    contact = _partial_release(graph, arm)
    call(graph, "grip", dict(arm=arm, gripper=1, contact=dict(contact, body="gripper")),
         dict(step=3, blocked=True, steps_used=0), n=0)
    old = m.version
    assert m.read("O1")["facts"]["holds/" + arm]["status"] == "releasing"
    graph.set_context(cell=2)
    args = {arm: dict(gripper=1), other: dict(hold=True)} if dual else dict(arm=arm, gripper=1)
    args["contact"] = contact
    call(graph, "move_both" if dual else "grip", args,
         dict(step=4, arms={arm: dict(holding=True, opening=.49)}), n=3)
    facts = m.read("O1")["facts"]
    assert all(facts[key + arm]["cycle"] == 2 for key in ("holds/", "operation/", "load/"))
    assert m.review_context(1)["arms"][arm]["entity"] == "O1"
    assert m.watched_arms() == {arm} and not m.release_in_progress(arm)
    assert "holds/" + arm not in m.read("O2")["facts"]
    assert facts["load/" + arm]["status"] == "needs_review"
    assert "offset" not in facts["load/" + arm] and "size" not in facts["load/" + arm]
    assert m.read("O1", old)["facts"]["load/" + arm]["offset"] == [0, 0, .02]
    call(graph, "scene", dict(op="payload", arm=arm, size=[.04, .04, .09]))
    new = m.read("O1")["facts"]["load/" + arm]
    assert new["status"] == "estimated" and new["cycle"] == 2
    call(graph, "wait", {}, dict(step=5, grasp_alerts={arm: dict(kind="visual_shift")}), n=1)
    assert m.pose_risk(90, target="O1")["entity"] == "O1"
    assert m.pose_risk(91, target="O2") is None


def test_stationary_reclose_without_obstacle_and_carry_have_one_subject(graph):
    m = graph.memory
    contact = _partial_release(graph, "right")
    call(graph, "grip", dict(arm="right", gripper=1), dict(step=3, holding=True), n=3)
    call(graph, "move_both", dict(left=dict(hold=True), contact=contact,
                                  right=dict(xyz=[.1, .2, .9], gripper=1)),
         dict(step=4, reached=True, arms=dict(right=dict(holding=True))), n=5)
    assert m.read("O1")["facts"]["holds/right"]["cycle"] == 2
    assert m.read("O2")["facts"]["proxy/O2"]["status"] == "estimated"


def test_first_close_on_payload_obstacle_has_no_known_subject(graph):
    box(graph, "O2")
    call(graph, "grip", dict(arm="right", gripper=1,
                             contact=dict(arm="right", body="payload", obstacle="O2", start=0)),
         dict(step=1, holding=True), n=3)
    assert graph.memory.review_context(1)["arms"]["right"]["entity"] is None
    assert "holds/right" not in graph.memory.read("O2")["facts"]


def test_handoff_receiver_prefers_giver_over_previous_grasp(graph):
    _partial_release(graph, "left")
    box(graph, "O3", x=-.3)
    close(graph, "right", name="O3")
    call(graph, "move_both", dict(left=dict(gripper=1), right=dict(hold=True),
                                  handoff=dict(stage="close", receiver="left")),
         dict(step=4, arms=dict(left=dict(holding=True))), n=3)
    facts = graph.memory.read("O3")["facts"]
    assert facts["holds/left"]["cycle"] != facts["holds/right"]["cycle"]
    assert "load/left" not in graph.memory.read("O1")["facts"]
    assert facts["load/left"]["status"] == "needs_review"


@pytest.mark.parametrize("event", ["loss", "full", "moved", "alert", "no_stop", "exit"])
def test_payload_contact_cannot_create_or_revive_an_unverified_subject(graph, event):
    m = graph.memory
    contact = _partial_release(graph, "left")
    if event == "loss":
        m.loss("left", 2)
    elif event == "full":
        call(graph, "wait", {}, dict(step=3, arms=dict(left=dict(opening=.99))), n=1)
    elif event == "moved":
        call(graph, "move_pose", dict(arm="left", xyz=[0, 0, .9]), dict(step=3, reached=True), n=4)
    elif event == "alert":
        call(graph, "wait", {}, dict(step=3, grasp_alerts={"left": dict(kind="visual_shift")}), n=1)
    elif event == "exit":
        call(graph, "move_pose", dict(arm="left", xyz=[0, 0, .9]),
             dict(step=3, reached=True, verified_exits=["left"]), n=4)
    graph.set_context(cell=2)
    call(graph, "grip", dict(arm="left", gripper=1, contact=contact),
         dict(step=4, holding=None if event == "no_stop" else True), n=3)
    assert m.review_context(1)["arms"]["left"]["entity"] is None
    assert all("holds/left" not in m.read(oid)["facts"] for oid in ("O1", "O2"))


def test_new_gripper_target_does_not_inherit_old_support_or_load_fit(graph):
    m = graph.memory
    contact = _partial_release(graph, "right")
    call(graph, "hold", dict(arm="right", active=True))
    box(graph, "O3", x=-.3)
    close(graph, "left", name="O3")
    other = m.read("O3")["facts"]["holds/left"]
    call(graph, "grip", dict(arm="right", gripper=1, contact=dict(contact, body="gripper")),
         dict(step=4, holding=True), n=3)
    assert m.review_context(1)["arms"]["right"]["entity"] == "O2"
    facts = m.read("O1")["facts"]
    assert "load/right" not in facts and "support/right" not in facts
    assert m.read("O3")["facts"]["holds/left"] == other
    assert "size" not in m.read("O2")["facts"].get("load/right", {})


def test_names_are_bound_before_host_dispatch(robot):
    labels = robot.objects(["long item", "stand"])
    labels.clear()
    robot.objects(aliases={"piece": "O1"})
    n = len(robot._ledger)
    with pytest.raises(ValueError, match="robo.objects"):
        robot.protect("extra", [0.0, 0.1, 0.8], [0.12, 0.08, 0.05])
    with pytest.raises(ValueError, match="robo.objects"):
        robot.locate("extra")
    assert len(robot._ledger) == n
    robot.protect("piece/rim", [0.0, 0.1, 0.8], [0.12, 0.08, 0.05])
    assert robot.memory("long item")["facts"]["proxy/piece/rim"]["entity"] == "O1"
    with pytest.raises(ValueError, match="cannot change"):
        robot.memory("stand", proxies=["piece/rim"])
    assert robot.objects(["long_item", "O1", "new part"]) == {
        "long item": "O1",
        "stand": "O2",
        "new part": "O3",
    }


@pytest.mark.parametrize("first", [True, False])
def test_part_never_replaces_or_suppresses_whole_object_fit(graph, first):
    box(graph, "O1")
    if first:
        measure(graph, "handle bar", x=0.09)
    box(graph, "O1/edge")
    if first:
        assert set(graph.memory.guards) == {"O1"}
    measure(graph, "long item", x=0.09)
    assert set(graph.memory.guards) == {"O1"}
    assert graph.memory.boxes["O1/edge"]["center"][0] == 0
    call(graph, "scene", dict(op="unprotect", name="O1/edge"))
    assert set(graph.memory.guards) == {"O1"}


def test_decisions_record_both_arm_goals_without_asserting_success(graph):
    call(
        graph,
        "move_both",
        dict(left={}, right={}),
        dict(step=1),
        n=1,
        owners={"left": 2, "right": 1},
    )
    archive = graph.memory.archive()
    decision = archive["decisions"][-1]
    assert decision["milestone_refs"] == {1: [["O1", "on", "O2"]], 2: ["O3"]}
    assert decision["assignments"] == {"left": 2, "right": 1}
    for label in ("O1", "stand", "handle_bar"):
        goal = graph.memory.read(label)["facts"]["goal/M1"]
        assert not goal["approved"] and goal["relation_id"] in decision["inputs"]
    assert "goal/M1" not in graph.memory.read("O3")["facts"]


def test_aliases_share_blocked_routes_and_preserve_purpose(graph):
    graph.set_preview_focus("O1/edge", "advance")
    graph.record_previews(
        [blocked()], [[waypoint(0.09)]], starts={"right": [0, 0, 0.94]}, skill="move"
    )
    (row,) = graph.recall_previews("handle bar", "advance")
    assert row["failed"] == 1
    assert graph.recall_previews("long item", "approach") == []
    assert graph.recall_previews("O3", "advance") == []


def partial(graph):
    box(graph, "handle bar/rim")
    close(graph, name="handle bar/rim", mid=1)
    call(
        graph, "grip", dict(arm="right", gripper=-1), dict(holding=False, opening=0.51, step=2), n=2
    )
    call(graph, "scene", dict(op="clear_payload", arm="right"))


def test_refusal_has_history_but_does_not_change_progress(graph):
    memory = graph.memory
    partial(graph)
    before = memory.version
    for cell in (2, 3):
        graph.set_context(cell=cell)
        refused = call(
            graph,
            "grip",
            dict(arm="right", gripper=-1),
            dict(
                blocked=True,
                step=3,
                reason="obstructed",
                steps_used=0,
                collision={"arm": "right", "obstacle": "stand"},
            ),
            n=0,
            ok=False,
        )
        memory.refusal(refused)
    assert memory.review_context(1)["recent_blocks"] == [
        dict(entity="O1", arm="right", reason="obstructed", count=2)
    ]
    assert memory.notice()["updates"][0]["repeated"] == 2
    assert "refusal/right/O1" not in memory.read("O1", before)["facts"]
    assert memory.read("O1")["operations"][-1]["status"] == "partial_open"
    graph.set_context(cell=4)
    call(
        graph,
        "move_pose",
        dict(arm="right", xyz=[0, 0.2, 0.9]),
        dict(step=4, reached=True, verified_exits=["right"]),
        n=3,
    )
    assert "recent_blocks" not in memory.review_context(1)
    assert memory.notice()["updates"][0]["withdrawal"] == "verified"
    call(graph, "wait", {}, dict(step=5, arms={"right": {"opening": 1.0}}), n=3)
    assert not memory.notice()
    history = memory.read("handle bar")["operations"]
    assert [row["status"] for row in history] == [
        "grasp",
        "partial_open",
        "withdrawn",
        "fully_open",
    ]
    assert history[1]["reported_holding"] is False
    assert {row["cycle"] for row in history} == {1}
    assert len(memory.read("O1", before)["operations"]) == 2
    assert "holds/right" not in memory.read("O1")["facts"]
    close(graph, name="handle bar/rim", mid=1)
    assert memory.read("O1")["operations"][-1]["cycle"] == 2
    assert memory.review_context(1)["arms"]["right"]["status"] == "grasp"


@pytest.mark.parametrize("n", [0, 1])
def test_dispute_wins_over_release_progress(graph, n):
    partial(graph)
    call(
        graph,
        "move_pose",
        dict(arm="right", xyz=[0, 0.2, 0.9]),
        dict(step=3, reached=True, verified_exits=["right"], grasp_alerts={"right": "shift"}),
        n=n,
    )
    assert graph.memory.read("O1")["operations"][-1]["status"] == "needs_review"
    graph.memory.loss("right", 4)
    assert graph.memory.read("O1")["operations"][-1]["status"] == "lost"
    assert graph.memory.pose_risk(1)["entity"] == "O1"
    assert not graph.memory.pose_risk(2)


def test_slide_of_part_invalidates_whole_object_without_relocating_it_to_part(graph):
    measure(graph, "long item")
    box(graph, "O1/edge", x=0.09)
    slide = dict(
        object="O1/edge", status="followed", center=[0.105, 0.1, 0.8], size=[0.02, 0.04, 0.05]
    )
    call(graph, "move_pose", dict(arm="left"), dict(step=1, slide=slide), n=5)
    facts = graph.memory.read("O1")["facts"]
    assert facts["position/O1"]["status"] == "needs_review"
    assert facts["proxy/O1/edge"]["center"] == slide["center"]


def test_visual_conflict_preserves_protection_until_fresh_measurement(graph):
    m = graph.memory
    box(graph, "O1")
    measure(graph, "long item", x=0.09)
    m.register("O1", [], [0.08, 0.1, 0.8], 2, ["cam_head", "cam_left_wrist"], 0)
    before = m.projection_key()
    first = m.observe("O1", evidence="cam_head", orientation="up")
    second = m.observe("handle bar", evidence="cam_head", orientation="down")
    assert second["conflicts"] == ["orientation"]
    assert second["invalidated"] == ["position", "candidate"]
    assert m.notice()["updates"][-1]["entity"] == "O1"
    assert m.pose_risk(1)["entity"] == "O1" and not m.pose_risk(2)
    assert m.read("O1", first["snapshot_id"])["facts"]["position/O1"]["status"] == "measured"
    assert m.read("O1")["facts"]["candidate/O1"]["status"] == "needs_review"
    assert m.observe("long item", evidence="cam_head", orientation="down")["snapshot_id"] == second["snapshot_id"]
    box(graph, "O1")
    measure(graph, "O1", found=False, center_xyz=None)
    box(graph, "O1")
    assert m.projection_key() == before and m.guards["O1"]["center"][0] == 0.09
    measure(graph, "O1")
    assert m.read("O1")["facts"]["position/O1"]["status"] == "measured"
    assert "candidate/O1" not in m.read("O1")["facts"] and not m.guards
    assert all("invalidated" not in row for row in m.notice()["updates"])


def test_visual_relation_follows_both_endpoints_and_preserves_snapshots(graph):
    m = graph.memory
    m.observe("O1", relation=("beside", "O3"), evidence="cam_head", uncertain=True)
    prior = m.version
    key = "visual/O1/relation"
    assert m.review_context(2)["visual_reports"][key]["status"] == "uncertain"
    call(graph, "preview_both", {}, owners={"right": 2})
    assert m.read("O3")["facts"][key]["relation_id"] in m.archive()["decisions"][-1]["inputs"]
    assert m.observe("O1", relation=("beside", "stand"), evidence="cam_head")["conflicts"] == ["relation"]
    assert key not in m.read("O3")["facts"] and key in m.read("O3", prior)["facts"]
    assert "visual_reports" not in m.review_context(2)
    box(graph, "stand")
    close(graph, name="stand")
    assert m.read("O1")["facts"][key]["status"] == "needs_review"
    assert "visual_reports" not in m.review_context(1)


def test_first_pose_report_after_motion_stales_only_older_fit(graph):
    m = graph.memory
    measure(graph, "O1")
    measure(graph, "O2")
    call(graph, "wait", {}, dict(step=1), n=1)
    measure(graph, "O3")
    assert m.observe("O1", evidence="cam_head", orientation="side", changed=True)["invalidated"] == ["position"]
    assert not m.observe("O3", evidence="cam_head", orientation="up")["invalidated"]
    assert m.read("O2")["facts"]["position/O2"]["status"] == "measured"
    m.observe("O2", evidence="cam_head", visibility="hidden")
    m.observe("O2", evidence="cam_right_wrist", orientation="up")
    assert m.read("O2")["facts"]["visual/O2/visibility"]["evidence"] == "cam_head"
    m.observe("O2", evidence="cam_head", orientation="up")
    assert "visual/O2/visibility" not in m.read("O2")["facts"]


def test_paraphrasing_a_report_does_not_disturb_geometry(graph):
    m = graph.memory
    measure(graph, "O1")
    m.observe("O1", evidence="cam_head", orientation="It is still upright. " * 5)
    call(graph, "wait", {}, dict(step=1), n=1)
    note = m.observe("O1", evidence="cam_head", orientation="Pose looks unchanged.")
    assert not note["conflicts"] and not note["invalidated"] and not m.pose_risk(1)
    m.observe("O1", evidence="cam_head", orientation="face-up")
    assert not m.observe("O1", evidence="cam_head", orientation="FACE_UP")["conflicts"]
    assert m.read("O1")["facts"]["position/O1"]["status"] == "measured"


def test_visual_shift_retires_previous_relation_but_keeps_same_frame_evidence(graph):
    m = graph.memory
    key = "visual/O1/relation"
    m.observe("O1", evidence="cam_head", relation=("above", "O2"))
    call(graph, "wait", {}, dict(step=1), n=1)
    m.observe("O2", evidence="cam_head", orientation="flat", changed=True)
    assert m.read("O1")["facts"][key]["status"] == "needs_review"
    m.observe("O1", evidence="cam_head", relation=("on", "O2"), uncertain=True)
    m.observe("O2", evidence="cam_right_wrist", orientation="flat", changed=True)
    assert m.read("O2")["facts"][key]["status"] == "uncertain"
    assert m.pose_risk(1) is None
