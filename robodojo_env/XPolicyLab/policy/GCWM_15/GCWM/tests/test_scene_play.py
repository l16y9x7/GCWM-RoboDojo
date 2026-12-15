"""Exercise the production graph binding through the offline tool loop."""

import json

import numpy as np

from GCWM.arms import FINISH_HOLD_STEPS
from GCWM.hosts.robodojo_cell import Cell
from GCWM.hosts.xpolicylab_bridge import STATUS_KEY, Bridge
from GCWM.play import play_episode
from GCWM.views import CAMERAS


class _Loopback(Bridge):
    """Echo joint commands as observations so every dispatched step is visible."""

    def __init__(self):
        super().__init__()
        self.actions = []
        self.update_obs({
            "instruction": "Open the left gripper beside the object.",
            "state": {
                "left_arm_joint_state": [0.0] * 6, "right_arm_joint_state": [0.0] * 6,
                "left_ee_joint_state": [0.5], "right_ee_joint_state": [1.0],
            },
            "vision": {c: {"color": np.full((120, 160, 3), 120, np.uint8)} for c in CAMERAS},
            "additional_info": {STATUS_KEY: {"step": 0, "step_limit": 40}},
        })

    def step(self, action, timeout_s=600.0):
        self.actions.append(action)
        self.update_obs({
            **self.get_obs(), "state": action,
            "additional_info": {STATUS_KEY: {"step": len(self.actions), "step_limit": 40}},
        })
        return self.get_obs()

    def finish(self):
        super().finish()
        self.episode_end({"success": bool(self.actions)})


def test_play_episode_requires_scene_refs_and_resets_between_runs(tmp_path):
    # Reuse both the Python process and the output directory.
    _check_episode(tmp_path, "block")
    _check_episode(tmp_path, "disk")


def _check_episode(tmp_path, item):
    bridge = _Loopback()
    steps, feedback, reviews = [], [], []
    command = "robo.set_gripper('left', robo.OPEN)"
    finish = ("finish", {"status": "success", "summary": "Gripper open"})
    turns = iter([
        ("python", {"code": command}),
        ("python", {"code": f"robo.objects([{item!r}])\n{command}"}),
        ("python", {"code": (
            "import harness\np, v = harness.Plan(), harness.Verify()\n"
            "p.add_milestone(target='Left gripper open')"
        )}),
        ("python", {"code": "p.add_milestone(target='Left gripper open', refs=['missing'])"}),
        ("python", {"code": (
            "mid = p.add_milestone(target='Left gripper open', evidence='finger gap', "
            f"refs=[('@left', 'beside', {item!r})])['id']\np.set_next(mid)\n{command}"
        )}),
        finish,
        ("python", {"code": "v.check(mid, ok=True, evidence='Gap visible now')"}),
        finish,
    ])

    def post(url, body, timeout):
        if body["model"] == "offline-actor":
            steps.append(len(bridge.actions))
            feedback[:] = [
                json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"
            ]
            name, args = next(turns)
            message = {"content": "", "tool_calls": [{
                "id": str(len(steps)), "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}
        else:
            assert body["model"] == "offline-judge"
            reviews.append(json.loads(body["messages"][-1]["content"][0]["text"]))
            message = {"content": json.dumps({"verdict": "approved", "reason": "Gap visible."})}
        return 200, {"choices": [{"message": message}]}

    result = play_episode(
        Cell(suite="arx_x5", task="local", seed=0, max_episode_steps=40), tmp_path,
        model="offline-actor", base_url="offline", api_key_env="GCWM_TEST_UNUSED",
        budget_s=30, max_turns=10, max_attempts=1, feedback="pure",
        boot_options={"env_only": True, "bridge": bridge},
        openai_options={
            "transport": post, "execution_reviewer_model": "offline-judge", "retries": 0,
        },
    )
    assert result["error"] is None, result["error"]
    assert steps == [0, 0, 0, 0, 0, 2, 2, 2], feedback
    for row in feedback[:4]:
        assert "ValueError" in row["exception"]
    assert feedback[5]["pending_milestones"] == [1]
    assert feedback[6]["milestone_reviews"][0]["verdict"] == "approved"
    assert result["finish"]["final_hold"]["steps_used"] == FINISH_HOLD_STEPS
    assert len(bridge.actions) == 2 + FINISH_HOLD_STEPS
    assert all(action["left_ee_joint_state"][0] == 1.0 for action in bridge.actions)
    refs = [["@left", "beside", "O1"]]
    assert [r["milestone"]["refs"] for r in reviews] == [refs]
    graph = json.loads((tmp_path / "scene_memory.json").read_text(encoding="utf-8"))
    assert graph["entities"] == {item: "O1"}
    assert graph["goals"]["1"]["approved"] is True
    assert graph["decisions"][0]["milestone_refs"] == {"1": refs}
