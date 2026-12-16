"""Check the real first message, graph setup and isolation from other policies."""

import json
import re

from GCWM.hosts.robodojo_cell import Cell
from GCWM.lite_prompt import API_COMMENTS, SKILLS
from GCWM.play import build_prompt_parts, play_episode
from GCWM.prompt import TaskCard, _signatures
from GCWM.robots import get_adapter

from .test_scene_play import _Loopback


def test_lite_only_changes_guide_and_keeps_live_signatures():
    prefixes = set()
    for i, demo in enumerate(("attached", "unavailable", "on_demand")):
        card = TaskCard("rgb", "private_label", i, f"Arrange {i + 1} objects.", [],
                        max_env_steps=9987, facts={"left gripper opening": 0.5 * i})
        opts = dict(demo_status=demo, images="on-sim-step", feedback="pure")
        full, task = build_prompt_parts(card, **opts)
        guide, lite_task = build_prompt_parts(card, lite_mode=True, **opts)
        assert task == lite_task and card.task_language in task
        assert "private_label" not in task and "9987" not in task
        assert len(guide) < len(full) / 3
        for name in ("objects", "memory", "preview_transport", "insert", "payload_world"):
            assert guide.count(f"\nrobo.{name}(") == 1
        assert all(term not in guide.lower() for term in (
            "reviewer", "approval", "astra", "gpt-", "remaining steps", "failed_approaches.json",
        ))
        assert build_prompt_parts(card, **opts) == (full, task)
        prefixes.add(guide)
    assert len(prefixes) == 1


def test_lite_comments_match_every_live_method_and_property():
    cls = get_adapter("robodojo_xpl_rgb").robot_cls
    signatures = _signatures(cls, "robo", compact=True, include_on_demand=True)
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    api = guide.split("```text\n", 1)[1].splitlines()
    assert signatures.keys() == API_COMMENTS.keys()
    for name, sig in signatures.items():
        comment = API_COMMENTS[name]
        assert comment.strip() and "\n" not in comment
        assert api.count(f"{sig}  # {comment}") == 1
    assert sum("  # " in line for line in api) == len(signatures)


def test_lite_skills_distinguish_compositions_from_callable_methods():
    cls = get_adapter("robodojo_xpl_rgb").robot_cls
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    assert guide.count(SKILLS) == 1
    assert "same milestone" in SKILLS
    for skill in ("Slide", "Grasp", "Pick", "Carry", "Place"):
        assert f"- {skill} " in SKILLS
        assert f"robo.{skill.lower()}(" not in guide
    for skill in ("Hold", "Transfer", "Insert", "Home"):
        assert f"- {skill} " in SKILLS and f"`robo.{skill.lower()}`" in SKILLS
    for method in re.findall(r"\brobo\.(\w+)", SKILLS):
        assert hasattr(cls, method), method


def test_lite_first_request_example_and_audit_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("GCWM_AUDIT_DIR", str(tmp_path / "inherited"))
    prompts = []

    def post(url, body, timeout):
        parts = body["messages"][0]["content"]
        first = next(p["text"] for p in parts if p["type"] == "text")
        prompts.append(first)
        if len(prompts) == 1:
            example = re.search(r"```python\n(.*?)\n```", first, re.S).group(1)
            name, args = "python", {"code": example + "\nprint(robo.memory(ids['object']))"}
        else:
            result = json.loads(body["messages"][-1]["content"])
            assert not result.get("error"), result
            assert "O1" in result["stdout"]
            name, args = "give_up", {"reason": "Offline sample complete"}
        message = {"content": "", "tool_calls": [{
            "id": str(len(prompts)), "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]}
        return 200, {"choices": [{"message": message}]}

    run = play_episode(
        Cell(suite="arx_x5", task="sample", seed=0, max_episode_steps=40), tmp_path,
        model="offline", base_url="offline", api_key_env="GCWM_TEST_UNUSED",
        max_turns=2, max_attempts=1, budget_s=20, images="on-sim-step", feedback="pure",
        boot_options={"env_only": True, "bridge": _Loopback()},
        openai_options={"lite_mode": True, "transport": post, "retries": 0},
    )
    assert run["error"] is None, run["error"]
    assert run["policy_mode"] == "lite"
    assert len(prompts) == 2 and prompts[0] == (tmp_path / "prompt.txt").read_text("utf8")
    assert not (tmp_path / "iteration.live.jsonl").exists()
    assert not (tmp_path / "inherited").exists()
    assert (tmp_path / "scene_memory.json").exists()
