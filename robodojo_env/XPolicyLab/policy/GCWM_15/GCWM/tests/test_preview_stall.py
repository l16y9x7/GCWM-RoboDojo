"""Repeat planning failures through the policy tool and the offline reviewer."""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from GCWM.arms import ArmToolkit
from GCWM.openai_runtime import run_openai_agent
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from tests.test_preview_search import PreviewBackend, _BLOCKED, _CLEAR

BLOCKED = f"robo.preview_both(**{_BLOCKED!r})"
PASS = f"robo.preview_both(**{_CLEAR!r})"
MOVE = f"robo.move_both(**{_CLEAR!r})"


@pytest.fixture
def station(tmp_path):
    backend = PreviewBackend()
    robot = RobodojoOfficialColourRobot(backend)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="none", feedback="pure")
    plan = dict(milestone_id=2, milestone_target="place", milestone_hint="in tray")
    tools.milestone_recorder = SimpleNamespace(context=lambda: plan, pending_acceptance=lambda: [])

    def run(code=BLOCKED):
        result = tools.execute_tool("python", {"code": code})
        assert result.ok and "motion_pause" not in result.result, result.result
        return result.preview_stall

    return backend, tools, plan, run


@pytest.mark.parametrize("interruption", [
    PASS, PASS + "\n" + BLOCKED, BLOCKED + "\n" + MOVE, "x = 1",
    "robo.preview_focus('part A', 'grasp')\n" + BLOCKED + "\nrobo.preview_focus('part B', 'grasp')",
])
def test_stall_counts_only_consecutive_blocked_cells(station, interruption):
    _, _, _, run = station
    assert not run() and not run()
    assert not run(interruption)
    assert not run() and not run()
    assert run()["blocked_cells"] == 3
    assert not any(run() for _ in range(4))


def test_stall_requires_milestone_or_explicit_focus(station):
    _, _, plan, run = station
    assert not run() and not run()
    plan["milestone_id"] += 1
    assert not run() and not run()
    plan.clear()
    assert not any(run() for _ in range(4))
    assert not run("robo.preview_focus('part A', 'grasp')\n" + BLOCKED)
    assert not run()
    assert not run("robo.preview_focus('part B', 'grasp')\n" + BLOCKED)
    assert not run()
    assert run() == dict(milestone_id=None, target="part B", purpose="grasp", blocked_cells=3)


def test_stall_treats_accuracy_rejection_as_blocked(station):
    backend, _, _, run = station
    backend.preview = lambda _: dict(feasible=True, predicted_reached=False)
    assert not run() and not run()
    assert run()["milestone_id"] == 2


@pytest.mark.parametrize(("reviewer", "image"), [(True, True), (True, False), (False, False)])
def test_stalled_previews_request_one_review_before_any_motion(station, tmp_path, reviewer, image):
    backend, toolkit, plan, _ = station
    frames = []

    def snapshot(step):
        frames.append(step)
        return {"cam_head": Image.new("RGB", (60, 45))}

    if image:
        backend._capture = SimpleNamespace(snapshot=snapshot)

    def call(key, code):
        return dict(id=key, type="function", function=dict(name="python", arguments=json.dumps({"code": code})))

    steps = iter([
        [call("one", BLOCKED)],
        [call("two", BLOCKED)],
        [call("three", "# Compare a different approach\n" + BLOCKED), call("queued", MOVE)],
        *[[call(f"more{i}", BLOCKED)] for i in range(3)],
        [dict(id="done", type="function", function=dict(
            name="finish", arguments=json.dumps(dict(status="success", summary="test done"))))],
    ])
    reviews, reports = [], {}

    def post(url, body, timeout):
        if "tools" in body:
            reports.update({m["tool_call_id"]: json.loads(m["content"])
                            for m in body["messages"] if m["role"] == "tool"})
            reply = dict(content="", tool_calls=next(steps))
        else:
            content = body["messages"][1]["content"]
            assert [part["type"] for part in content] == (["text", "image_url"] if image else ["text"])
            reviews.append(json.loads(content[0]["text"]))
            failure = dict(approach="lift", evidence="blocked", retry_if="new contact")
            reply = dict(content=json.dumps(dict(advice="Use another grip.", failure=failure)))
        return 200, {"choices": [{"message": reply}]}

    run_openai_agent("scene", [], toolkit, model="offline", base_url="offline", api_key=None,
                     max_turns=10, budget_s=30, out_dir=tmp_path / "run", transport=post,
                     execution_reviewer=reviewer, review_plan=lambda: plan)
    if not reviewer:
        assert len(backend.moves) == 1 and not reviews
        assert "execution_review" not in reports["three"]
        return
    assert not backend.moves
    assert frames == ([0] if image else [])
    assert len(reviews) == 1
    assert reviews[0]["preview_stall"]["target"] == "place"
    assert reviews[0]["unverified_actor_comment"] == "Compare a different approach"
    assert "actor_intent" not in reviews[0] and "strategy_question" in reviews[0]
    assert reviews[0]["preview_history"][0]["failed"] == 3
    assert reports["queued"]["skipped_after"] == "three"
    assert reports["three"]["execution_review"] == dict(
        step=0, advice="Use another grip.", blocked_preview_cells=3)
    assert "motion_pause" not in reports["three"]
