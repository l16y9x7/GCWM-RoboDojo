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
    from GCWM.play import build_prompt
    from GCWM.prompt import TaskCard

    card = TaskCard(
        suite="arx_x5", task="", seed=0, task_language="Move the object.", object_names=[],
        max_env_steps=98765, facts={"native action budget": "98765", "opening": "both open"},
    )
    prompt = build_prompt(card, budget_s=54321, budget_mode=mode)
    for private in ("98765", "54321", "native action budget", "simulator step budget", "step_limit"):
        assert private not in prompt
    assert "both open" in prompt and "Move the object." in prompt
    assert "steps_used" in prompt and "truncated" in prompt
    assert "robo.move_both(" in prompt and "class DualMove(" in prompt
    assert "Move one arm at a time" not in prompt
    assert "Do not start moving the working" not in prompt


def test_fixed_prompt_is_shared_across_tasks_and_layouts():
    from GCWM.play import build_prompt, build_prompt_parts
    from GCWM.prompt import TaskCard

    def render(task, seed, instruction):
        card = TaskCard("arx_x5", task, seed, instruction, [])
        fixed, description = build_prompt_parts(card, images="on-sim-step", feedback="pure")
        prompt = build_prompt(card, images="on-sim-step", feedback="pure")
        assert task not in prompt and str(seed) not in prompt
        assert prompt == fixed + "\n\n" + description
        assert description == card.render() and "# Task card" not in fixed
        assert "robodojo" not in prompt.lower()
        assert instruction in description and instruction not in fixed
        return fixed

    fixed = render("private_a", 987651, "Lift the target.")
    assert fixed == render("private_b", 987652, "Pour water into the container.")
    assert fixed.startswith("You control a dual-arm robot.")
    assert fixed.count("# Milestones") == 1
    assert fixed.count("# Workflow\n") == fixed.count("import harness") == 1
    assert fixed.index("first Python call") < fixed.index("import harness") < fixed.index("## Camera views")
    sections = ["# Workflow", "import harness", "plan milestones", "# Controls and observations",
                "`robo` is already initialized",
                "python(code)", "## Camera views",
                "A panel is", "`panels`", "## Observation API", "robo.show(camera=",
                "robo.inspect_views(panels)", "## Fixed camera intrinsics", "## Measuring a scene",
                "### Measurement API", "# Demonstrations", "## Demo API",
                "# Milestones", "## Goal and milestones",
                "plan.set_goal(goal)", "## Verify outcomes", "## Update the plan", "## Milestone API",
                "plan.revise(", "# Execution guidelines"]
    assert [fixed.index(label) for label in sections] == sorted(fixed.index(label) for label in sections)
    assert "You have `np`" not in fixed and "log(value)" not in fixed
    assert "image_return" not in fixed
    views = " ".join(fixed.split("## Camera views", 1)[1].split("## Observation API", 1)[0].split())
    assert "one previously shown camera view" in views and "ordered list of 1–6 dictionaries" in views
    assert "object moved with the gripper" in views and "shifted relative to the fingers" in views
    assert "Review frames may also show L/R gripper openings" in views
    assert "`motion.arms`" in fixed and "`robo.state().arm(arm).gripper`" in fixed
    assert "critical outcomes" not in fixed
    observation = fixed.split("## Observation API\n", 1)[1].split("## Fixed camera intrinsics", 1)[0]
    assert all(line.startswith("robo.") for line in observation.splitlines() if line.strip())
    for name in ("state", "image", "show", "inspect_views", "sim_frames", "artifact"):
        assert fixed.split("## Fixed camera intrinsics", 1)[0].count(f"robo.{name}(") == 1
    assert fixed.count("robo.inspect_views(panels)") == 1
    assert "full-resolution view" in views and "endpoint RGB array" in views
    assert "for each needed camera in the same cell after the last motion" in views
    assert "only delivered views are accessible" in views
    assert fixed.count("display(image)") == 1 and "NumPy is loaded as `np`" in fixed
    assert "Each placement" not in fixed and "Both can advance together." not in fixed
    assert "pour" not in fixed.lower()
    assert fixed.index("robo.demo()") < fixed.index("# Milestones") < fixed.index("plan.add_milestone(")
    assert "Measure poses in the live scene" in fixed and "gripper events" in fixed
    assert "robo.demo(frames=selected_frames)" in fixed and "start/end/count" in fixed
    assert "next_check" not in fixed and "depends_on" not in fixed
    assert fixed.index("`panels`") < fixed.index("panels=[dict(") < fixed.index("# Execution guidelines")
    placement = " ".join(fixed.split("### Place\n", 1)[1].split("###", 1)[0].split())
    assert '`robo.contact_check` with `"release"`' in placement
    assert all(word in placement for word in ("holding=True", "gap_mm", "opening", "grasp_check"))
    assert "even on an open surface" in placement and "Recheck before widening" in placement
    assert "flat_support=True" in placement and "No side view is needed just to see the underside" in placement
    assert "A top face alone cannot confirm support" in placement
    assert placement.index("confirm detachment") < placement.index("robo.clear_payload(arm)")
    assert "fixed orientation and gap" in placement and "finish opening in place" in placement
    insertion = " ".join(fixed.split("### Insert\n", 1)[1].split("### Home\n", 1)[0].split())
    assert "required_pairs" in insertion and "paired_views" in insertion
    assert insertion.index("Preview each stroke") < insertion.index('`robo.contact_check` with `"insert"`')
    assert "Keep the entrance, axis and tolerance fixed" in insertion
    assert "check each independent contact before release" in placement
    assert "keep the grip and confirm seating from a view that exposes it" in placement
    assert "remeasure the same relation from another view" in placement
    assert "including its uncertainty, falls outside the allowed range" in placement


def test_core_api_notes_follow_the_live_signatures():
    from GCWM.play import build_prompt_parts
    from GCWM.prompt import api_reference

    system, task = build_prompt_parts(SimpleNamespace(render=lambda: "Task only."))
    assert "### robo." not in system and task == "Task only."
    signatures = {line.split("(", 1)[0]: line for line in api_reference(compact=True).splitlines()
                  if line.startswith("robo.") and "(" in line}
    blocks = {}
    for method in (
        "segment", "locate", "back_project", "intersect_plane", "project",
        "check_projection", "triangulate", "approach_gap", "move_to", "move_both",
        "set_gripper", "contact_view", "contact_check", "protect", "payload",
        "preview_focus", "preview_history", "preview_both", "preview_routes", "preview_layouts",
        "grasp_check", "transfer", "held_tip", "insert", "home",
    ):
        signature = signatures["robo." + method]
        assert " -> " in signature and system.splitlines().count(signature) == 1
        block = system.split(signature + "\n", 1)[1].split("\n\n", 1)[0]
        assert block.startswith("  Args  ") and block.count("\n  Returns  ") == 1, method
        blocks[method] = block

    assert "nonempty text labels" in blocks["preview_focus"]
    assert "current_state" in blocks["preview_history"] and "last_reason" in blocks["preview_history"]
    assert 'result["feasible"] and result["predicted_reached"]' in blocks["preview_both"]
    assert 'result["routes"][i]' in blocks["preview_routes"] and "zero-based" in blocks["preview_routes"]
    assert all(key in blocks["preview_layouts"] for key in (
        "First omit `shifts_xy`", "pickup=dict(name=part, xyz=grasp_tcp, held_span_mm=held_width)",
        "baseline_feasible", "passing_shift_indices",
        "last_n", "layouts[0]", "passing_indices", "coverage", "head.px_per_cm", "relocation"))
    assert "result.reason or result.ik_error" in blocks["move_to"]
    assert "also_frame=[far_edge_xyz]" in blocks["contact_view"]
    assert all(key in blocks["contact_view"] for key in (
        "empty, unassigned hand", "also_frame", "reference", 'v["feasible"]', 'robo.move_both(**v["move_both"])', 'v["camera"]'))
    assert all(key in blocks["contact_check"] for key in (
        "working arm", 'purpose="release"', 'purpose="insert"', "step=s", "{name: camera}",
        "matching every edge", "flat_support=True", "two visible support edges including the far edge",
        "edges={name: (row, col)}", "distinct", 'result["status"] == "ready"', "Any motion invalidates"))
    assert "`.holding` is None" in blocks["transfer"] and "confirmed=True" in blocks["transfer"]
    assert "required_pairs" in blocks["held_tip"] and "correction_reached" in blocks["insert"]
    assert all(key in blocks["contact_view"] for key in (
        "precision_ok", "predicted_lateral_error_m", "predicted_axial_error_m", "cameras"))
    assert all(key in blocks["approach_gap"] for key in ("refine=True", "alignment", "next_action"))
    assert "position_error_m < tolerance" not in blocks["insert"]
    assert all(rule in blocks["insert"] for rule in (
        "error_m < gap_m + depth",
        "lateral_offset_m + lateral_error_m <= tolerance", "error_m < depth",
        "plane_point=[x, y, z]", "paired_views={name: {cam: [", "for name in required_pairs}",
    ))
    assert 'result["plan_status"] == "completed"' in system and 'result["ok"]' in system


def test_demo_availability_changes_only_the_task_card():
    from GCWM.play import build_prompt_parts
    from GCWM.prompt import TaskCard

    card = TaskCard("arx_x5", "private", 0, "Move the target.", [])
    options = dict(images="on-sim-step", feedback="pure")
    fixed, original = build_prompt_parts(card, **options)
    for status, message in [
        ("attached", "Demo grid attached"),
        ("unavailable", "No demo available"),
        ("on_demand", "Demo availability unchecked"),
    ]:
        system, task = build_prompt_parts(card, demo_status=status, **options)
        header, note, description = task.split("\n", 2)
        assert system == fixed
        assert note.startswith("- " + message)
        assert header + "\n" + description == original


@pytest.mark.parametrize("mode, expected", [
    ("on-motion", "the latest overview"),
    ("on-primitive", "one overview per action"),
    ("on-sim-step", "up to six overviews"),
    ("on-demand", "Request views as needed"),
    ("none", "Automatic motion images are off"),
])
@pytest.mark.parametrize("feedback", ["pure", "rich"])
def test_definitions_describe_the_selected_feedback_before_planning(mode, expected, feedback):
    from GCWM.play import build_prompt_parts

    fixed, task = build_prompt_parts(SimpleNamespace(render=lambda: "Local task"), images=mode, feedback=feedback)
    opening, body = fixed.split("# Milestones")
    assert expected in opening and expected not in body
    assert "With `xyz`, omit `gripper` or use `robo.KEEP`" in opening
    assert "unfinished opening continues to its target" in opening
    assert ("motion_pause.reason" in opening) == (feedback == "pure")
    assert ("last action's outcome" in opening) == (feedback == "pure")
    assert ("stderr" in opening) == (feedback == "rich")
    assert ("displayed `sim frame` as `sim_step`" in opening) == (mode == "on-sim-step")
    assert opening.count("## Camera views") == 1 and task == "Local task"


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


def test_skill_table_pairs_examples_and_atomic_phases_with_motion_rules():
    import json

    contract = arm_contract(budget_s=60, max_env_steps=100, images="on-primitive")
    skills, execution = contract.split("## Skills\n", 1)[1].split("## Motion calls\n", 1)
    rules = execution.split("## Motion rules\n", 1)[1]
    assert "robo." not in skills
    assert skills.lstrip().startswith("A skill is a high-level guide")
    rows = [[field.strip() for field in row.strip("|").split("|")]
            for row in skills.splitlines() if row.startswith("| ")][2:]
    names = ["Slide", "Grasp", "Pick", "Place", "Carry", "Hold", "Transfer", "Insert", "Home"]
    assert [row[0] for row in rows] == names
    examples = {}
    for name, example, check, phases in rows:
        examples[name] = json.loads(example.strip("`"))
        assert examples[name] and check and "→" in phases
        assert rules.count(f"### {name}\n") == 1
    assert set(examples["Slide"]) == {"arm", "object", "mode", "contact_xyz", "delta_xy"}
    assert examples["Slide"]["mode"] in {"push", "pull"}
    assert {"grasp_depth_m", "grasp_xyz", "gap_mm"} <= examples["Pick"].keys()
    assert set(examples["Carry"]) == {
        "object", "left_contact", "right_contact", "target_pose", "support",
    }


def test_slide_guides_supported_push_and_pull_with_a_visual_trial():
    from GCWM.play import build_prompt_parts

    fixed, _ = build_prompt_parts(SimpleNamespace(render=lambda: "Task only."), images="on-sim-step")
    plan, skills = fixed.split("## Skills\n", 1)
    assert "prefer Slide over Pick if the task allows it" in " ".join(plan.split())
    slide = " ".join(skills.split("### Slide\n", 1)[1].split("### ", 1)[0].split())
    assert "robo.slide(" not in fixed
    assert "near side" in slide and "far edge" in slide and "`push`" in slide and "`pull`" in slide
    assert "robo.preview_layouts" in slide and 'body="gripper"' in slide
    assert 'path="line"' in slide and "robo.KEEP" in slide
    assert slide.index("short, level stroke") < slide.index("object travel and rotation") < slide.index("robo.protect")
    assert "replan before continuing" in slide and "settled pose" in slide


def test_carry_guides_shared_load_moves_and_seating_checks():
    contract = arm_contract(budget_s=60, max_env_steps=100, images="on-primitive")
    carry = " ".join(contract.split("### Carry\n", 1)[1].split("###", 1)[0].split())
    assert "robo.carry(" not in contract
    assert all(name in carry for name in ("robo.preview_both", "robo.move_both", "robo.KEEP"))
    assert "shorter path waits" in carry and "partial motion" in carry
    assert "both ends are supported before a separate release" in carry
    assert 'contact=dict(arm=other, obstacle=payload_name, body="gripper", start=0)' in carry
    assert '"left_payload"' in carry and '"right_payload"' in carry
    assert "measure the axial gap" in contract


def test_the_contract_includes_planning_motion_and_image_context_rules():
    from GCWM.play import build_prompt_parts

    system, _ = build_prompt_parts(SimpleNamespace(render=lambda: "Task only."), images="on-primitive")
    contract = system.split("# Execution guidelines\n", 1)[1].split("# Class definitions", 1)[0]
    flat = " ".join(contract.split())
    headings = [line for line in contract.splitlines() if line.startswith("## ")]
    start = headings.index("## Plan and act")
    assert headings[start:] == [
        "## Plan and act", "## Skills", "## Motion calls", "## Arm coordination",
        "## Contact views", "## Path checks", "## Motion rules",
        "## Unexpected outcomes", "## Scoring and completion",
    ]
    assert "### Unexpected outcomes" not in contract
    recovery, completion = flat.split("## Unexpected outcomes", 1)[1].split("## Scoring and completion")
    assert "plan.recheck" in recovery and "ok=False" in recovery
    assert "do not open, withdraw or home" in completion
    assert "Follow the requested final state" not in flat.split("## Unexpected outcomes", 1)[0]
    assert "next action" in flat and "A milestone may require several skills" in flat
    coordination = flat.split("## Arm coordination", 1)[1].split("## Contact views", 1)[0]
    assert "Before each motion, check ready milestones" in coordination
    assert "give both hands a role" in coordination
    assert "just far enough to clear the other as it advances" in coordination
    assert "Return home only if needed" in coordination
    assert "With no other work, use the free wrist to watch the working hand" in coordination
    assert "from its current view or during an already planned move" in coordination
    assert "repositioning a movable support or target" in flat
    assert "Start with default shifts and `pickup`" in flat
    assert "Protect the support, part and neighbours first" in flat and "fixed pickup exit" in flat
    assert "remeasure moved features" in flat
    assert "plan both releases" in coordination and "stagger independent pickups" in coordination
    assert "local correction and release" in coordination
    assert "Never turn a loaded hand for a camera view" in flat
    assert "single turns ≥45° are blocked" in flat and "flat_support=True" in flat
    assert "task_turn" not in flat
    assert "grasp=dict(contacts=[p,q], width_mm=w, error_mm=e)" in flat
    assert "Never narrow below the required gap" in flat
    assert "required face, orientation, contact and support" in flat
    assert "measured opening" in completion
    assert "Pair independent moves in `robo.move_both`" in coordination
    assert "whichever hand finishes first" in coordination
    assert "a retreat with the next approach" in coordination
    assert "When the hands advance different milestones" in coordination
    assert "check_result" not in flat
    assert "robo.move_both(left, right, milestones=dict(left=left_id, right=right_id))" in flat
    assert "shared outcome, use the same ID" in flat
    assert "gripper-only" in coordination and "omit a side using `dict(hold=True)`" in coordination
    assert "partial credit" in flat and "highest attainable tier" in flat
    assert "all-or-nothing" in flat and "full goal" in flat
    assert "independent observations for one decision in a single call" in flat
    assert "robo.inspect_views" in system and "stable measurements" in flat
    assert "compare matches and fit geometry in the same cell" in flat
    assert "request a view that distinguishes them" in flat
    assert "plan.recheck(ids, reason=...)" in flat and "robo.wait" in flat
    assert "what must stay fixed" in flat and "Establish support first" in flat
    assert "Log drift and a revised brace" in flat and "Verify stability before continuing" in flat
    paths = flat.split("## Path checks", 1)[1].split("### Preview API", 1)[0]
    assert "single clear free-space segment" in paths and "prechecks internally" in paths
    assert "For tight or precise approaches preview the full entry" in paths
    assert "up to four distinct routes in one `robo.preview_routes` call, best first" in paths
    assert "Stop searching once a route passes preview and fits the intended contact" in paths
    preview = flat.split("### Preview API", 1)[1].split("## Motion rules", 1)[0]
    assert "reachability and collision risk without moving" in preview
    assert all(f"robo.preview_{name}(" in preview for name in ("focus", "history", "both", "routes", "layouts"))
    assert "`feasible` and `predicted_reached`" in preview
    motion = flat.split("## Motion calls", 1)[1].split("## Arm coordination", 1)[0]
    assert motion.index("robo.move_to(") < motion.index("robo.move_both(") < motion.index("robo.set_gripper(")
    assert "Omit `pitch`, `yaw` and `roll` (degrees) for translation at the current orientation" in motion
    assert "`move_to` dict without `arm` or `contact`" in motion
    assert "preview=True" not in motion
    assert "avoid blocking the target or working feature in `cam_head` throughout the motion" in flat
    assert "including any preceding turn" in flat and 'first `result["routes"][i]` in input order' in preview
    assert "also_frame" in flat and "robo.approach_gap(views, direction, step=s, previous=before)" in flat
    assert 'robo.move_both(**v["move_both"])' in flat
    assert 'plans without moving' in flat.lower() and 'v["feasible"]' in flat and 'v["camera"]' in flat
    views = flat.split("## Contact views", 1)[1].split("## Path checks", 1)[0]
    assert "opposite wrist" not in views and "distinct original pixels" in views
    assert (views.index("head and working wrist first") < views.index("Move the other wrist for a better view")
            < views.index("only during precision work, when a critical detail remains hidden"))
    assert "That hand must be empty and unassigned" in views
    assert "Confirm support at the destination" in flat
    assert "every required contact" in views and "Insufficient precision returns diagnostics only" in views
    assert 'robo.contact_check(arm, "release")' not in flat
    assert 'robo.contact_check(arm, purpose,' in flat and "Any motion invalidates the check" in flat
    assert "check each independent contact" in flat
    assert "dict(hold=True)" in motion and "dict(gripper=gripper)" in motion
    assert "Grip commands apply at motion start" in motion
    assert "before the first tool call" not in contract
    plan = flat.split("## Plan and act", 1)[1].split("## Skills", 1)[0]
    assert "Reuse a valid preview while state, route and constraints are unchanged" in plan
    assert "same call only if the start and target are unchanged and all required evidence is available" in plan
    assert "Stop for a new view" in plan and "precision approach or test lift" in plan
    assert "`milestone` (ID), `skill`, `phase`, `args` and `check`" in flat
    assert '"grasp_xyz":"p"' in flat and "point_2d" not in flat
    assert '"grasp_depth_m":"d"' in flat and "along the entry direction" in flat
    assert "Use that midpoint as `grasp_xyz`" in flat
    assert "within the parent skill" in flat
    assert "dictionaries describe intent" not in flat
    assert "using only the listed APIs" in flat
    assert "Implement Pick" not in flat
    assert "even with reached=True" in flat and "reopens a regressed milestone" in flat
    assert "Read the diagnosis before choosing the next action" in flat
    assert "verify.check(milestone_id, ok=False, evidence=...)" in flat
    assert "MoveTo" not in flat and "fixed base" not in flat
    assert "Slow down for precision work, brief contact or an unstable load" in flat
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
    assert "maintain that hand's joint and grip targets" in flat and "robo.hold(arm, active=False)" in flat
    assert "neither moves the arm nor grasps the object" in flat
    assert "one handover stage per call" in flat
    assert "one correction or inward stroke per call" in flat
    assert "initial joint angles in one call, preserving grip commands" in flat
    assert "directly above the destination" in flat.split("### Place", 1)[1].split("### Carry", 1)[0]
    assert "give both arms targets in the same `robo.move_both` call" in flat
    assert "back out with the jaws open and realign to its new pose" in flat
    assert "small test lift or a short pull" in flat and "fixed relative to both pads" in flat
    pick = flat.split("### Pick ", 1)[1].split("### Place ", 1)[0]
    assert "large or slippery objects" in pick and "stable grip" in pick
    assert pick.index("Use Carry") < pick.index("then close") < pick.index("small test lift")
    assert "only if the returned views show" in pick and "fixed relative to both pads" in pick
    assert "keep the grip and check another angle" in flat
    assert "Separate release from the next approach" in flat
    assert "end the call" in flat and "Retry a failed approach only after a material change" in flat
    assert "first sign of trouble by step and frame" in flat
    assert "If the view is unclear, inspect another angle" in flat
    assert "before 'close'" in flat and "giver stays closed" in flat
    assert "robo.demo(" not in flat
    assert "measurement error and tracking deviation" in flat
    assert "`confirmed=True` only after visual confirmation" in flat
    assert "Zero opening can still hold" not in flat
    assert "'release' with nonempty `evidence` of receiver support" in flat
    assert "Test that the object follows the receiver" in flat
    assert "## Additional Robot-specific Guidance" not in contract
    assert "Keep actions that require inspecting a result" not in contract
    # the final state comes from the task description, not from a fixed rule
    assert "Follow the requested final state" in flat
    assert "do not open, withdraw or home" in flat
    assert "both arms are home" not in flat and "fully open" not in flat
    assert "### Insert\n" in contract and "### Transfer\n" in contract and "### Home\n" in contract
    assert "keeps the entrance in the working wrist's view while preserving the insertion axis" in flat
    assert "match each leading feature to its own entrance in two current views" in flat
    assert "only when all pairs are visible and aligned within clearance, including measurement uncertainty" in flat
    assert "total depth from the entrance (m)" in flat
    assert "measured progress at every pair" in flat
    assert flat.index("Preview each stroke") < flat.index('`robo.contact_check` with `"insert"`')
    assert "max_context_images" not in contract
    assert "head view and both wrist views" not in contract
    assert "vertically downward orientation" not in contract
