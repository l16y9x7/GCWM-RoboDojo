"""Offline motion attribution through the actor's actual Python workspace."""
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from GCWM.arms import ArmResult, ArmToolkit
from GCWM.evidence import MilestoneRecorder
from GCWM.execution_review import reviewed_plan
from GCWM.harness import seed_workspace
from GCWM.play import _use_workspace
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot


@pytest.fixture
def episode(tmp_path):
    work = tmp_path / "workspace"
    seed_workspace(work)
    image = BytesIO()
    Image.new("RGB", (64, 48)).save(image, format="PNG")
    sim = SimpleNamespace(actions=[], blocked=None, refused=False)

    def dispatch(name, args):
        if name == "preview_both":
            return {"feasible": True}
        if name == "hold":
            return {"active": True}
        if name == "view_env_state":
            return {"step": len(sim.actions), "state": {}}
        sim.actions.append(name)
        assert "milestones" not in args
        result = dict(reached=True, steps_used=1, blocked=False)
        if name == "move_both" and sim.refused:
            result.update(reached=False, blocked=True, steps_used=0, reason="no path", left=None, right=None)
        elif name == "move_both":
            for side in ("left", "right"):
                if args[side].get("hold"):
                    result[side] = None
                    continue
                blocked = sim.blocked in (side, "both")
                result[side] = dict(reached=not blocked, blocked=blocked, steps_used=1)
            result.update(reached=not sim.blocked, blocked=bool(sim.blocked))
        return {"step": len(sim.actions), "state": {}, "log": {"result": result}}

    backend = SimpleNamespace(execute_tool=dispatch, solved=lambda: False, env_steps=lambda: len(sim.actions),
                              artifact=lambda name, step: image.getvalue())
    robot = RobodojoOfficialColourRobot(backend)
    tools = ArmToolkit(robot, workspace=work, images=False, feedback="pure")
    recorder = MilestoneRecorder(robot, work, tmp_path / "run")
    tools.milestone_recorder, tools.image_context_provider = recorder, recorder.drain
    with _use_workspace(work):
        import harness.events
        harness.events.bind(recorder)
        sim.run = lambda code: tools.execute_tool("python", {"code": code})
        sim.history = harness.Verify().recent
        sim.plan = harness.Plan()
        sim.recorder, sim.robot = recorder, robot
        yield sim


PAIR = "left=dict(xyz=[-.2, 0, .9]), right=dict(xyz=[.2, 0, .9])"


def test_motion_uses_current_id_at_dispatch_and_skips_readonly_calls(episode):
    result = episode.run(f"""
import harness
p = harness.Plan()
a = p.add_milestone(target='first')['id']
b = p.add_milestone(target='second')['id']
p.set_next(b)
robo.preview_both({PAIR})
robo.hold('left')
robo.move_to([.2, 0, .9], arm='right')
p.set_next(a)
robo.move_to([-.2, 0, .9], arm='left')
""")
    assert result.ok, result.result
    assert episode.actions == ["move_pose", "move_pose"]
    assert [(r["milestone_id"], r["arm"]) for r in episode.history()] == [(2, "right"), (1, "left")]


def test_correction_uses_first_reopened_id_instead_of_next_pending_outcome(episode):
    episode.recorder.review_completion = lambda payload: {"verdict": "approved", "step": 0}
    result = episode.run("""
import harness
p, v = harness.Plan(), harness.Verify()
for target in ("first", "second", "third"):
    p.add_milestone(target=target)
v.check(1, ok=True, evidence="first confirmed")
v.check(2, ok=True, evidence="second confirmed")
""")
    assert result.ok, result.result
    assert episode.recorder.context()["milestone_id"] == 3
    assert episode.plan.recheck([3, 2, 1, 2], reason="shifted") == {"reopened": [2, 1], "next_id": 2}
    assert episode.recorder.context()["milestone_hint"] == "second"
    assert episode.plan.recheck(3, reason="unchanged") == {"reopened": [], "next_id": 2}
    result = episode.run("""
robo.move_to([.2, 0, .9], arm='right')
p.set_next(1)
robo.move_to([-.2, 0, .9], arm='left')
""")
    assert result.ok, result.result
    assert [(r["milestone_id"], r["arm"]) for r in episode.history() if "action" in r] == [
        (2, "right"), (1, "left")
    ]
    assert episode.plan.show(compact=True)[2]["status"] == "pending"


def test_partial_motion_keeps_results_and_failed_evidence_on_their_own_ids(episode):
    episode.blocked = "right"
    result = episode.run(f"""
import harness
p = harness.Plan()
r_id = p.add_milestone(target='first')['id']
l_id = p.add_milestone(target='second')['id']
p.set_next(l_id)
robo.move_both({PAIR}, milestones={{'left': l_id, 'right': r_id}})
robo.wait(1)
""")
    assert episode.actions == ["move_both"], result.result
    assert result.result["motion"]["milestones"] == {"left": 2, "right": 1}
    rows = [(r["milestone_id"], r["arm"], r["status"]) for r in episode.history()]
    assert sorted(rows) == [(1, "right", "failed"), (2, "left", "passed")]
    assert [m["status"] for m in episode.plan.show(compact=True)] == ["active", "active"]
    assert [c["milestone"]["id"] for c in result.image_contexts if c and c.get("milestone")] == [1]
    after = episode.recorder.context()
    review = reviewed_plan(ArmResult({}), 1, {}, after, episode.robot._ledger.records)
    assert review["milestone_id"] == 1 and review["milestone_target"] == "first"


def test_shared_motion_has_one_record_and_still_requires_verification(episode):
    episode.plan.add_milestone(target="shared outcome")
    result = episode.run(f"robo.move_both({PAIR})")
    assert result.ok, result.result
    row, = episode.history()
    assert (row["milestone_id"], row["arm"], row["status"]) == (1, "both", "passed")
    assert episode.plan.show(compact=True)[0]["status"] == "active"


@pytest.mark.parametrize(("statuses", "current", "expected"), [
    (["active", "active"], 2, 2),
    (["active", "pending"], None, 1),
    (["pending"], None, 1),
    (["active", "active"], None, None),
    (["pending", "pending"], None, None),
])
def test_lite_pair_uses_selected_or_unique_goal_without_approving(
        episode, statuses, current, expected):
    import harness.events

    robot = episode.robot
    memory = robot._ledger.memory
    robot._lite_mode = memory.lite_mode = True
    harness.events.bind(episode.recorder, scene=memory)
    for i, status in enumerate(statuses, 1):
        name = f"item {i}"
        robot.objects([name])
        episode.plan.add_milestone(target=f"place {name}", refs=[name], status=status)
    episode.plan.set_next(current)
    assert memory.active_goal == episode.recorder.context()["milestone_id"] == expected
    result = episode.run(f"robo.move_both({PAIR})")
    assert result.ok and episode.actions == ["move_both"], result.result
    assert memory.archive()["decisions"][-1]["milestone_id"] == expected
    assert [(r["arm"], r["milestone_id"]) for r in episode.history()] == (
        [("both", expected)] if expected else []
    )
    assert episode.recorder.pending_acceptance() == list(range(1, len(statuses) + 1))
    assert len(episode.plan.show(compact=True)) == len(statuses)


def test_lite_pair_respects_explicit_ids_and_ignores_completed_goal(episode):
    episode.robot._lite_mode = episode.robot._ledger.memory.lite_mode = True
    episode.recorder.review_completion = lambda payload: {"verdict": "approved", "step": 0}
    for target in ("first", "second"):
        episode.plan.add_milestone(target=target, status="active")
    episode.plan.set_next(1)
    assert episode.run(f"robo.move_both({PAIR}, milestones=dict(left=2, right=1))").ok
    assert [(r["arm"], r["milestone_id"]) for r in episode.history()] == [("left", 2), ("right", 1)]
    episode.plan.mark(1, "completed", note="First observed")
    episode.plan.set_next(None)
    assert episode.recorder.context()["milestone_id"] == 2
    result = episode.run(f"robo.move_both({PAIR}, milestones=dict(left=1, right=2))")
    assert result.ok and episode.actions == ["move_both", "move_both"]
    assert episode.recorder.pending_acceptance() == [2]
    assert [(r["arm"], r["milestone_id"]) for r in episode.history()] == [
        ("left", 2), ("right", 1), ("right", 2)
    ]
    decision = episode.robot._ledger.memory.archive()["decisions"][-1]
    assert decision["assignments"] == {"right": 2} and decision["milestone_id"] is None


@pytest.mark.parametrize(("supplied", "hold_right", "expected"), [
    ({"left": 2}, False, {"left": 2}),
    ({"left": 2, "right": 99}, False, {"left": 2}),
    ({"left": "2", "right": 1}, False, {"right": 1}),
    ({"left": True, "right": 2}, False, {"right": 2}),
    ({"left": 2, "right": 1, "unused": 3}, True, {"left": 2}),
    ({"right": 2}, True, {}),
    ({"left": 99, "right": False}, False, {}),
    ({"both": 1}, False, {}),
    ([], False, {}),
])
def test_lite_partial_milestones_match_graph_and_motion(episode, supplied, hold_right, expected):
    import harness.events

    robot = episode.robot
    memory = robot._ledger.memory
    robot._lite_mode = memory.lite_mode = True
    harness.events.bind(episode.recorder, scene=memory)
    for name in ("first", "second"):
        robot.objects([name])
        episode.plan.add_milestone(target=f"place {name}", refs=[name], status="active")
    episode.plan.set_next(1)
    args = "dict(xyz=[-.2,0,.9]), dict(hold=True)" if hold_right else PAIR
    result = episode.run(
        f"m = {supplied!r}\nrobo.move_both({args}, milestones=m)\nassert m == {supplied!r}")
    assert result.ok and episode.actions == ["move_both"], result.result
    assert {row["arm"]: row["milestone_id"] for row in episode.history()} == expected
    decision = memory.archive()["decisions"][-1]
    assert decision["milestone_id"] is None and decision["assignments"] == expected
    assert set(decision.get("milestone_refs", {})) == set(expected.values())
    assert episode.recorder.pending_acceptance() == [1, 2]


def test_lite_partial_ids_do_not_create_a_plan(episode):
    import harness.events

    robot = episode.robot
    memory = robot._ledger.memory
    robot._lite_mode = memory.lite_mode = True
    memory.enable_graph()
    harness.events.bind(episode.recorder, scene=memory)
    command = f"robo.move_both({PAIR}, milestones=dict(left=1))"
    for names in ([], ["part"]):
        robot.objects(names)
        result = episode.run(command)
        assert "Before motion" in str(result.result)
        assert not episode.actions and not episode.history() and not episode.plan.show(compact=True)
    episode.plan.add_milestone(target="place part", refs=["part"])
    assert episode.run(command).ok and episode.actions == ["move_both"]
    assert episode.recorder.pending_acceptance() == [1]


@pytest.mark.parametrize("mapping", [{"left": 1}, {"left": 1, "right": 99}])
def test_invalid_mapping_cannot_start_motion(episode, mapping):
    episode.plan.add_milestone(target="first")
    result = episode.run(f"robo.move_both({PAIR}, milestones={mapping!r})")
    assert result.result.get("exception") or result.result.get("motion_pause"), result.result
    assert not episode.actions and not episode.history()


def test_motion_before_planning_creates_no_milestone(episode):
    result = episode.run("robo.move_to([.2, 0, .9])")
    assert result.ok, result.result
    assert episode.actions == ["move_pose"]
    assert not episode.history() and not episode.plan.show(compact=True)


def test_mapping_is_per_action_and_legacy_checks_do_not_double_count(episode):
    episode.plan.add_milestone(target="first")
    episode.plan.add_milestone(target="second")
    move = f"robo.move_both({PAIR}, milestones=dict(left=1, right=2))"
    result = episode.run(f"""
import harness
r = {move}
verify = harness.Verify()
verify.check_result(1, r, arm='left')
verify.check_result(2, r, arm='right')
""")
    assert result.ok, result.result
    assert episode.run(move).ok
    assert [(r["action"], r["step"], r["milestone_id"]) for r in episode.history()] == [
        ("move_both", step, mid) for step in (1, 2) for mid in (1, 2)
    ]
    result = episode.run(f"robo.move_both({PAIR})")
    assert result.result["motion_pause"]["action"] == "milestone_assignment"
    assert len(episode.actions) == 2
    assert episode.run(f"robo.move_both({PAIR}, milestones=dict(left=2, right=2))").ok
    assert [r["arm"] for r in episode.history()] == ["left", "right", "left", "right", "both"]


@pytest.mark.parametrize("refused", [True, False])
def test_no_motion_or_two_failures_cannot_blame_one_milestone(episode, refused):
    episode.plan.add_milestone(target="first")
    episode.plan.add_milestone(target="second")
    episode.refused, episode.blocked = refused, "both"
    before = episode.recorder.context()
    result = episode.run(f"robo.move_both({PAIR}, milestones=dict(left=1, right=2))\nrobo.wait(1)")
    assert episode.actions == ["move_both"], result.result
    assert [(r["milestone_id"], r["status"]) for r in episode.history()] == [
        (mid, "not_executed" if refused else "failed") for mid in (1, 2)
    ]
    after = episode.recorder.context()
    if refused:
        assert before == after
    assert "milestone_id" not in reviewed_plan(result, 1, before, after, episode.robot._ledger.records)


def test_hold_and_grip_are_not_evidence_of_a_completed_goal(episode):
    episode.plan.add_milestone(target="first")
    result = episode.run("""
robo.move_both(dict(hold=True), dict(xyz=[.2, 0, .9]), milestones=dict(right=1))
robo.set_gripper('left', robo.OPEN)
robo.wait(1)
robo.home()
""")
    assert result.ok, result.result
    assert [(r["action"], r.get("arm"), r["status"]) for r in episode.history()] == [
        ("move_both", "right", "passed"), ("grip", "left", "needs_verification"),
        ("wait", None, "needs_verification"), ("home", "both", "passed")
    ]
    assert episode.recorder.pending_acceptance() == [1]


def test_recording_error_stops_later_motion_without_retrying(episode, monkeypatch):
    import harness

    def fail(*args, **kwargs):
        raise OSError("disk full")

    episode.plan.add_milestone(target="first")
    monkeypatch.setattr(harness.Verify, "check_result", fail)
    result = episode.run("robo.move_to([.2, 0, .9])\nrobo.wait(1)")
    assert episode.actions == ["move_pose"]
    assert "logging failed" in result.result["motion_pause"]["reason"]
    assert episode.robot._ledger.records[-1].summary["recording_error"] == "OSError"


def test_transfer_and_insertion_require_observation_even_after_motion(episode, monkeypatch):
    episode.plan.add_milestone(target="shared outcome")
    # Supply the contact precondition separately from the stroke result.
    monkeypatch.setattr(episode.robot, "_require_contact_check", lambda arm, purpose: None)
    result = episode.run("""
robo.transfer('left', 'open')
robo.insert(target=[.2, 0, .9], direction=[0, 0, -1], depth=.01, arm='right')
""")
    assert result.ok, result.result
    assert [(r["action"], r["arm"], r["status"]) for r in episode.history()] == [
        ("move_both", "right", "needs_verification"), ("insert", "right", "needs_verification")
    ]
    assert episode.recorder.pending_acceptance() == [1]
