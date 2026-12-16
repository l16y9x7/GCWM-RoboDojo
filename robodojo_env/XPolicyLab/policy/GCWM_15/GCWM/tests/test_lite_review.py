"""Exercise actor-only decisions over the regular tool loop without a model or simulator."""

import json
from types import SimpleNamespace

import pytest

from GCWM.arms import FINISH_HOLD_STEPS, ArmToolkit
from GCWM.hosts.robodojo_cell import Cell
from GCWM.openai_runtime import run_openai_agent
from GCWM.play import play_episode

from .test_scene_play import _Loopback
from .test_views import robot  # noqa: F401


def _actor(turns, feedback):
    calls = iter(turns)

    def post(url, body, timeout):
        assert body["model"] == "actor"
        tools = {t["function"]["name"]: t["function"] for t in body["tools"]}
        assert "approval" not in tools["give_up"]["description"]
        feedback[:] = [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]
        name, args = next(calls)
        message = {"content": "", "tool_calls": [{
            "id": str(len(feedback)), "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]}
        return 200, {"choices": [{"message": message}]}

    # Include the full policy's settings to exercise precedence during deployment.
    return dict(lite_mode=True, execution_reviewer=True, execution_reviewer_model="reviewer",
                retries=0, transport=post)


def _only_actor(stats, count):
    assert not stats["errors"]
    assert stats["options"]["lite_mode"] and not stats["options"]["execution_reviewer"]
    assert stats["requests"] == count and stats["models"] == ["actor"]
    assert stats["milestone_review_requests"] == 0
    assert stats["give_up_requests"] == stats["review_requests"] == 0


def test_lite_claims_update_graph_and_recheck_still_blocks_finish(tmp_path):
    bridge = _Loopback()
    feedback = []
    finish = ("finish", {"status": "success", "summary": "Open beside the object"})
    turns = [
        ("python", {"code": (
            "import harness\np, v = harness.Plan(), harness.Verify()\n"
            "obj = robo.objects(['block'])['block']\n"
            "p.add_milestone(target='Left gripper open', refs=[('@left', 'beside', obj)])\n"
            "p.set_next(1)\nrobo.set_gripper('left', robo.OPEN)"
        )}),
        finish,
        ("python", {"code": "v.check(1, ok=False, evidence='Cannot see the gap yet')"}),
        finish,
        ("python", {"code": "p.mark(1, 'completed', note='Gap visible')"}),
        ("python", {"code": "p.recheck(1, reason='Possible obstruction')"}),
        finish,
        ("python", {"code": "v.check(1, ok=True, evidence='Gap still visible')"}),
        finish,
    ]
    result = play_episode(
        Cell(suite="arx_x5", task="local", seed=0, max_episode_steps=40), tmp_path,
        model="actor", base_url="offline", api_key_env="GCWM_TEST_UNUSED",
        budget_s=30, max_turns=12, max_attempts=1, feedback="pure",
        boot_options={"env_only": True, "bridge": bridge, "audit_dir": ""},
        openai_options=_actor(turns, feedback),
    )
    assert result["error"] is None, result["error"]
    _only_actor(result["generation"], len(turns))
    assert all(feedback[i]["pending_milestones"] == [1] for i in (1, 3, 6))
    assert all("milestone_reviews" not in item for item in feedback)
    assert result["finish"]["status"] == "success"
    assert len(bridge.actions) == 2 + FINISH_HOLD_STEPS
    graph = json.loads((tmp_path / "scene_memory.json").read_text(encoding="utf8"))
    assert graph["goals"]["1"]["approved"] is True
    lines = (tmp_path / "milestones/checks.jsonl").read_text(encoding="utf8").splitlines()
    checks = [json.loads(line) for line in lines]
    milestones = [c["milestone"] for c in checks]
    assert [m["status"] for m in milestones] == ["active", "completed", "completed"]
    assert all(m["source"] == "policy_self_check" for m in milestones)
    decisions = [m["verification"]["acceptance"] for m in milestones[1:]]
    assert [d["reason"] for d in decisions] == ["Gap visible", "Gap still visible"]
    assert all(d["source"] == "policy_self_check" for d in decisions)
    assert [d["step"] for d in decisions] == [c["source"]["native_step"] for c in checks[1:]]


@pytest.mark.parametrize("blocked", [False, True])
def test_lite_give_up_still_requires_safe_home(robot, tmp_path, monkeypatch, blocked):  # noqa: F811
    tools = ArmToolkit(robot, workspace=tmp_path / "work", feedback="pure")
    homes, feedback = [], []
    reason = "No further accessible targets."
    avoid = [[[.1, .2, .3], [.2, .3, .4]]]

    def home(*, arm, avoid):
        homes.append((arm, avoid))
        return SimpleNamespace(reached=not blocked, blocked=blocked, truncated=False,
                               reason="Blocked" if blocked else None, steps_used=0)

    monkeypatch.setattr(robot, "home", home)
    turns = [("give_up", {"reason": reason, "avoid": avoid})]
    stats = run_openai_agent(
        "task", [], tools, model="actor", base_url="offline", api_key=None,
        budget_s=30, max_turns=3, out_dir=tmp_path / "run",
        should_stop=lambda: bool(homes) and blocked, **_actor(turns, feedback),
    )
    _only_actor(stats, 1)
    assert tools.review_give_up is None and homes == [("both", avoid)]
    if blocked:
        assert tools.finish is None
    else:
        assert tools.finish["status"] == "abandoned"
        assert tools.finish["give_up_review"]["source"] == "policy_self_check"
        assert tools.finish["summary"] == reason
