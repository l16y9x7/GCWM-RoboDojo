"""Offline checks of the contract ``GCWM.play`` puts at the head of the prompt."""

from __future__ import annotations

import sys

import pytest

from GCWM import sandbox
from GCWM.arms import arm_contract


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

    assert render("private_a", 987651, "Lift the target.") == render(
        "private_b", 987652, "Leave the target supported."
    )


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


def test_the_contract_includes_planning_motion_and_image_context_rules():
    contract = arm_contract(budget_s=60, max_env_steps=100, images="on-primitive")
    flat = " ".join(contract.split())
    assert "## Planning and summaries" in contract
    assert "## Planning principles" in contract
    assert "## Motion rules" in contract
    assert "what must stay fixed" in flat and "Establish support first" in flat
    assert "log the drift in verify.check with the bracing hand" in flat
    assert "Verify stability before continuing" in flat
    assert "at most four total before reassessing" in flat
    assert "Stop at the first suitable path" in flat and "Avoid Cartesian grids" in flat
    assert "A gripper-only side takes OPEN or CLOSE" in flat
    assert "Plan (before the first tool call" in contract
    assert "Summary (after every tool result)" in contract
    assert "Next step and where to stop for observation" in contract
    assert "offset_below_grasp" in contract and "pause lateral travel" in contract
    assert "from opposite sides" in contract
    assert "Move to a pre-grasp position near the target" in contract
    assert "material and friction as uncertain from appearance alone" in flat
    assert "middle of both finger pads" in flat and "check actual depth" in flat
    assert "test just clear of support" in flat and "change depth, angle or grasp point" in flat
    assert "approach direction and the jaw closing axis separately" in flat
    assert "Prefer side entry when it seats the pads deeper" in flat
    assert "closing across a wider span" in flat
    assert "end that call before moving again" in flat
    assert "Before retrying, give the evidence, likely cause or uncertainty" in flat
    assert "Move the other hand to a suitable observation position" in contract
    assert "robo.handoff(giver, stage" in flat and "'close' keeps the giver gripping" in flat
    assert "robo.demo()" in flat and "reference scenes" in flat
    assert "robo.demo(start=30, end=60, count=6)" in flat and "gripper events" in flat
    assert "Zero opening can still hold" in flat and "confirmed=True" in flat
    assert "'release' with evidence describing its secure grasp" in flat
    assert "Verify the object follows the receiver" in flat
    assert "## Additional Robot-specific Guidance" not in contract
    assert "Keep actions that require inspecting a result" not in contract
    # the final state comes from the task description, not from a fixed rule
    assert "read the task description for the final state it requires" in flat
    assert "do not open, withdraw or home" in flat
    assert "both arms are home" not in flat and "fully open" not in flat
    assert "### Insertion" in contract
    assert "Insert only after alignment is confirmed" in contract
    assert "max_context_images" not in contract
    assert "head view and both wrist views" not in contract
    assert "vertically downward orientation" not in contract
