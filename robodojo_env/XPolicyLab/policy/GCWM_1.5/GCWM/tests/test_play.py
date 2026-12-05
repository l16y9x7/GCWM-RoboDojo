"""Offline checks of the contract ``GCWM.play`` puts at the head of the prompt."""

from __future__ import annotations

from GCWM.arms import arm_contract


def test_the_contract_includes_planning_motion_and_image_context_rules():
    contract = arm_contract(budget_s=60, max_env_steps=100, images="on-primitive")
    flat = " ".join(contract.split())
    assert "## Module 1: Planning and Summary Pattern" in contract
    assert "## Module 2: Planning Principles" in contract
    assert "## Module 3: Motion Rules" in contract
    assert "Plan (before the first tool call" in contract
    assert "Summary (after every tool result)" in contract
    assert "Plan follows planning principles: yes / no / not applicable" in contract
    assert "from opposite sides" in contract
    assert "Move to a pre-grasp position near the target" in contract
    assert "closing the gripper from the current position should grasp the object" in flat
    assert "Do not pick up irregular objects that are prone to slipping" in contract
    assert "Move the other hand to a suitable observation position" in contract
    assert "The holding hand may release only after the receiving hand's secure grasp" in contract
    assert "## Additional Robot-specific Guidance" not in contract
    assert "Keep actions that require inspecting a result" not in contract
    # the final state comes from the task description, not from a fixed rule
    assert "read the task description for the final state it requires" in flat
    assert "do not open, withdraw or home" in flat
    assert "both arms are home" not in flat and "fully open" not in flat
    assert "### Insertion" in contract
    assert "Insert only after alignment is confirmed" in contract
    assert "max_context_images" in contract
    assert "head view and both wrist views" not in contract
    assert "vertically downward orientation" not in contract
