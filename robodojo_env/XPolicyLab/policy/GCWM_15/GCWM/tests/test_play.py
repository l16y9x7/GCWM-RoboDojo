"""Offline checks of the contract ``GCWM.play`` puts at the head of the prompt."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from GCWM import sandbox
from GCWM.arms import arm_contract


def test_new_episode_starts_with_a_clean_workspace_even_in_a_reused_process(tmp_path):
    from GCWM.play import _reset_workspace, _use_workspace

    workspace, _ = _reset_workspace(tmp_path)
    original_cwd = Path.cwd()
    with _use_workspace(workspace):
        Path("harness/failed_approaches.json").write_text('{"1": ["previous failure"]}')
        Path("last_episode_helper.py").write_text("value = 42")
        assert import_module("last_episode_helper").value == 42
        import_module("harness.plan")
    assert Path.cwd() == original_cwd and str(workspace) not in sys.path
    assert "last_episode_helper" not in sys.modules
    workspace, _ = _reset_workspace(tmp_path)
    with _use_workspace(workspace):
        assert Path("harness/failed_approaches.json").read_text().strip() == "{}"
        assert not Path("harness/plan.json").exists()
        assert not Path("last_episode_helper.py").exists()


def test_episode_clears_only_its_own_workspace_before_boot(tmp_path, monkeypatch):
    from GCWM.play import play_episode
    from GCWM.robots import get_adapter

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "stale.py").touch()
    preview_archive = tmp_path / "preview_history.json"
    preview_archive.write_text('[{"target": "previous episode"}]')
    peer = tmp_path / "another-run" / "workspace" / "active.py"
    peer.parent.mkdir(parents=True)
    peer.touch()

    def offline_boot(*args, **kwargs):
        assert not (workspace / "stale.py").exists()
        assert (workspace / "harness/failed_approaches.json").read_text().strip() == "{}"
        raise RuntimeError("offline boot")

    monkeypatch.setattr(get_adapter("robodojo_xpl_rgb").host_module(), "boot", offline_boot)
    cell = SimpleNamespace(suite="offline", task="", seed=0, max_episode_steps=1, cuda_device=0)
    result = play_episode(cell, tmp_path, model="offline")
    assert result["error"]["message"] == "offline boot" and peer.is_file()
    assert preview_archive.read_text().strip() == "[]"


@pytest.mark.parametrize("mode", ["wall", "calls"])
def test_prompt_keeps_limits_private_even_when_replaying_an_old_card(mode):
    from GCWM.harness import build_harness_prompt
    from GCWM.play import build_prompt
    from GCWM.prompt import TaskCard

    card = TaskCard(
        suite="arx_x5", task="", seed=0, task_language="Move the object.", object_names=[],
        max_env_steps=98765, facts={"native action budget": "98765", "opening": "both open"},
    )
    prompt = build_harness_prompt(build_prompt(card, budget_s=54321, budget_mode=mode))
    for private in ("98765", "54321", "native action budget", "simulator step budget", "step_limit"):
        assert private not in prompt
    assert "both open" in prompt and "Move the object." in prompt
    assert "steps_used" in prompt and "truncated" in prompt
    assert "robo.move_both(" in prompt and "class DualMove(" in prompt
    assert "Move one arm at a time" not in prompt
    assert "Do not start moving the working" not in prompt


def test_fixed_prompt_is_shared_across_tasks_and_layouts():
    from GCWM.harness import build_harness_prompt
    from GCWM.play import build_prompt
    from GCWM.prompt import TaskCard

    def render(task, seed, instruction):
        card = TaskCard("arx_x5", task, seed, instruction, [])
        prompt = build_harness_prompt(build_prompt(card, images="on-sim-step", feedback="pure"))
        assert task not in prompt and str(seed) not in prompt
        fixed, description = prompt.split("# Task card")
        assert instruction in description and instruction not in fixed
        return fixed

    fixed = render("private_a", 987651, "Lift the target.")
    assert fixed == render("private_b", 987652, "Pour water into the container.")
    assert "pour" not in fixed.lower()


def test_contract_reports_missing_packages_without_restricting_imports(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "skimage", None)
    sandbox.module_note.cache_clear()
    try:
        prompt = arm_contract(budget_s=60, max_env_steps=100, images="on-primitive")
        available, missing = prompt.split("Unavailable here (skip these imports): ")
        assert "numpy" in available and "scipy" not in available and "skimage" not in available
        assert "scipy" in missing and "skimage" in missing
        assert "inspect.signature(fn)" in prompt
        cell = {"__builtins__": sandbox.make_builtins(tmp_path)}
        code = "import inspect, itertools, string, uuid\nsig = inspect.signature(uuid.uuid4)"
        exec(code, cell)
        assert str(cell["sig"]) == "()"
        assert sandbox.audit_source(code) == []
        with pytest.raises(ModuleNotFoundError):
            exec("import scipy", cell)
    finally:
        sandbox.module_note.cache_clear()


def test_import_audit_and_workspace_guard_remain_active(tmp_path):
    cell = {"__builtins__": sandbox.make_builtins(tmp_path)}
    exec("import os", cell)
    assert sandbox.audit_source("import os") == ["import:os"]
    assert sandbox.blocked_names("robo._backend") == ["_backend"]
    with pytest.raises(PermissionError):
        cell["__builtins__"]["open"](tmp_path.parent / "outside.txt")


def test_carry_guides_shared_load_moves_and_seating_checks():
    import json

    contract = arm_contract(budget_s=60, max_env_steps=100, images="on-primitive")
    example = next(line.strip().strip("`") for line in contract.splitlines() if '"skill":"Carry"' in line)
    assert set(json.loads(example)["args"]) == {
        "object", "left_contact", "right_contact", "target_pose", "support",
    }
    carry = " ".join(contract.split("### Carry\n", 1)[1].split("###", 1)[0].split())
    assert "robo.carry(" not in contract
    assert all(name in carry for name in ("robo.preview_both", "robo.move_both", "robo.KEEP"))
    assert "shorter path waits" in carry and "partial motion" in carry
    assert "both ends are supported before a separate release" in carry
    assert "measure the axial gap" in contract


def test_the_contract_includes_planning_motion_and_image_context_rules():
    contract = arm_contract(budget_s=60, max_env_steps=100, images="on-primitive")
    flat = " ".join(contract.split())
    assert "## Plan and act" in contract
    assert "partial credit" in flat and "highest attainable tier" in flat
    assert "all-or-nothing" in flat and "full goal" in flat
    assert "independent observations for one decision in a single call" in flat
    assert "robo.inspect_views(panels)" in flat and "stable measurements" in flat
    assert "compare matches and fit geometry in the same cell" in flat
    assert "request a view that distinguishes them" in flat
    assert "plan.recheck(ids, reason=...)" in flat and "robo.wait" in flat
    assert "what must stay fixed" in flat and "Establish support first" in flat
    assert "Log drift and a revised brace" in flat and "Verify stability before continuing" in flat
    assert "rank up to four routes" in flat and "robo.preview_routes(candidates)" in flat
    assert "Keep the current wrist orientation for translation" in flat
    assert "Omit `pitch`, `yaw` and `roll` unless reach, contact, clearance or the required final pose" in flat
    assert "visible together in `cam_head` throughout the motion" in flat
    assert "preceding turn when the approach requires one" in flat and "first feasible route in that ranked order" in flat
    assert "also_frame" in flat and "robo.approach_gap(..., previous=before)" in flat
    assert "check each independent contact" in flat
    assert "gripper-only side takes dict(gripper=robo.OPEN) or CLOSE" in flat
    assert "before the first tool call" not in contract
    assert "End the call when you need to see the result" in flat
    assert '"skill":"Pick","phase":"approach"' in flat and '"check":' in flat
    assert '"grasp_xyz":"p"' in flat and "point_2d" not in flat
    assert '"grasp_depth_m":"d"' in flat and "along the entry direction" in flat
    assert "Use that midpoint as `grasp_xyz`" in flat
    assert "within the parent skill" in flat
    assert "skill dictionary guides your actions" in flat
    assert "using only the listed APIs" in flat
    assert "Implement Pick with arm motions and gripper commands" in flat
    assert "even with reached=True" in flat and "reopens a regressed milestone" in flat
    assert "Read the diagnosis before choosing the next action" in flat
    assert "verify.check(milestone_id, ok=False, evidence=...)" in flat
    assert "Normally omit image_return" in arm_contract(budget_s=60, max_env_steps=100, images="on-sim-step")
    assert "MoveTo" not in flat and "fixed base" in flat
    assert "Transfer, Insert and Home" in flat and "robo.transfer(giver, stage" in flat
    assert "robo.handoff" not in flat and "robo.preview_home" not in flat
    assert "only a changed decision, milestone status or new evidence" in flat
    assert "If nothing changed, call the tool directly" in flat
    assert "offset_below_grasp" in contract and "stop lifting or carrying" in flat
    assert "from opposite sides" in contract
    assert "Plan back from release" in flat and "reach both poses" in flat
    assert "closing axis across opposing faces" in flat and "visible pad contacts" in flat
    assert "upper width estimate" in flat and "centering uncertainty plus clearance on each side" in flat
    assert "outer faces of both open fingers along the entire entry path" in flat
    assert "Keep that gap through the approach" in flat
    assert "Close in a separate command" in flat and "both pads straddle the target at grasp depth" in flat
    assert "support the far end with the free hand" in flat
    assert "Hold is a support role" in flat and "robo.hold(arm, active=False)" in flat
    assert "give both arms targets in the same `robo.move_both` call" in flat
    assert "back out with the jaws open and realign to its new pose" in flat
    assert "small test lift or a short pull" in flat and "fixed relative to both pads" in flat
    assert "keep the grip and check another angle" in flat
    assert "Separate release from the next approach" in flat
    assert "end the call" in flat and "Retry a failed approach only after a material change" in flat
    assert "first sign of trouble by step and frame" in flat
    assert "If the view is unclear, inspect another angle" in flat
    assert "'close' keeps the giver gripping" in flat
    assert "robo.demo()" in flat and "Measure poses in the live scene" in flat
    assert "robo.demo(frames=" in flat and "start/end/count" in flat and "gripper events" in flat
    assert "robo.demo(frames=selected_frames)" in flat and '"arm":"<chosen hand>"' in flat
    assert "measurement error and tracking deviation" in flat
    assert "confirmed=True only after visual confirmation" in flat
    assert "Zero opening can still hold" not in flat
    assert "'release' with evidence of secure contact" in flat
    assert "Test that the object follows the receiver" in flat
    assert "## Additional Robot-specific Guidance" not in contract
    assert "Keep actions that require inspecting a result" not in contract
    # the final state comes from the task description, not from a fixed rule
    assert "Follow the requested final state" in flat
    assert "do not open, withdraw or home" in flat
    assert "both arms are home" not in flat and "fully open" not in flat
    assert "### Insert, Transfer and Home" in contract
    assert "match each leading feature to its own entrance in two current views" in flat
    assert "required_pairs" in contract and "paired_views" in contract
    assert "only when all pairs are visible and aligned within clearance, including measurement uncertainty" in flat
    assert "max_context_images" not in contract
    assert "head view and both wrist views" not in contract
    assert "vertically downward orientation" not in contract
