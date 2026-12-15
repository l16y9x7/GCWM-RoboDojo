"""Exercise the production graph binding through the offline tool loop."""

import json
from copy import deepcopy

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
    first_prompt = _check_episode(tmp_path, "block")
    second_prompt = _check_episode(tmp_path, "disk")
    assert first_prompt == second_prompt


def test_iteration_journal_keeps_graph_snapshots_outside_prompt(tmp_path):
    original = _check_episode(tmp_path / "plain", "piece_a")
    out = tmp_path / "audit"
    assert _check_episode(out, "piece_a", audit=True) == original
    rows = [json.loads(line) for line in (out / "iteration.live.jsonl").read_text("utf8").splitlines()]
    assert any(r["kind"] == "reply" and r["issue"] for r in rows)
    checks = [r for r in rows if r["kind"] == "check"]
    assert checks and checks[0]["decision"]["milestone_refs"] == {"1": [["@left", "beside", "O1"]]}
    assert all(r["snapshot_id"] == r["decision"]["snapshot_id"] for r in checks)
    versions = [snap["snapshot_id"] for r in rows for snap in r.get("deltas", ())]
    assert versions == [f"v{i + 1}" for i in range(len(versions))]


def _check_episode(tmp_path, item, audit=False):
    bridge = _Loopback()
    steps, feedback, reviews = [], [], []
    prefix = []
    command = "robo.set_gripper('left', robo.OPEN)"
    finish = ("finish", {"status": "success", "summary": "Gripper open"})
    turns = iter([
        ("python", {"code": command}),
        ("python", {"code": f"ids = robo.objects([{item!r}])"}),
        ("python", {"code": f"robo.objects([{item!r}])\n{command}"}),
        ("python", {"code": (
            "import harness\np, v = harness.Plan(), harness.Verify()\n"
            "p.add_milestone(target='Left gripper open')"
        )}),
        ("python", {"code": "p.add_milestone(target='Left gripper open', refs=['missing'])"}),
        ("python", {"code": (
            f"ids = robo.objects([{item!r}, 'base'], aliases={{'piece': ids[{item!r}]}})"
        )}),
        ("python", {"code": "ids = robo.objects(aliases={'piece': 'O1', 'stand': 'O2'})"}),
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
            # Capture the actual next request, before later appends can mask a missing delta.
            # During registration there is no motion or milestone image eviction.
            if not bridge.actions:
                assert body["messages"][:len(prefix)] == prefix
                prefix[:] = deepcopy(body["messages"])
            current = [
                json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"
            ]
            assert current[:len(feedback)] == feedback
            assert len(current) == len(steps) - 1
            feedback[:] = current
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
        budget_s=30, max_turns=13, max_attempts=1, feedback="pure",
        boot_options={"env_only": True, "bridge": bridge, "audit_dir": "." if audit else ""},
        openai_options={
            "transport": post, "execution_reviewer_model": "offline-judge", "retries": 0,
        },
    )
    assert result["error"] is None, result["error"]
    assert steps == [0] * 8 + [2] * 3, feedback
    for i in (0, 2, 3, 4):
        assert "ValueError" in feedback[i]["exception"]
    # Assignment has no expression echo. The actor must receive only changed bindings.
    assert not feedback[1].get("stdout") and "value" not in feedback[1]
    deltas = [row.get("scene_memory", {}) for row in feedback]
    assert {i: d["objects"] for i, d in enumerate(deltas) if d.get("objects")} == {
        1: {item: "O1"}, 5: {"base": "O2"},
    }
    assert {i: d["aliases"] for i, d in enumerate(deltas) if d.get("aliases")} == {
        5: {"piece": "O1"}, 6: {"stand": "O2"},
    }
    assert feedback[8]["pending_milestones"] == [1]
    assert feedback[9]["milestone_reviews"][0]["verdict"] == "approved"
    assert result["finish"]["final_hold"]["steps_used"] == FINISH_HOLD_STEPS
    assert len(bridge.actions) == 2 + FINISH_HOLD_STEPS
    assert all(action["left_ee_joint_state"][0] == 1.0 for action in bridge.actions)
    refs = [["@left", "beside", "O1"]]
    assert [r["milestone"]["refs"] for r in reviews] == [refs]
    graph = json.loads((tmp_path / "scene_memory.json").read_text(encoding="utf-8"))
    assert graph["entities"] == {item: "O1", "base": "O2"}
    assert graph["aliases"] == {"piece": "O1", "stand": "O2"}
    assert graph["goals"]["1"]["approved"] is True
    assert graph["decisions"][0]["milestone_refs"] == {"1": refs}
    return result["prompt"]["sha256"]
