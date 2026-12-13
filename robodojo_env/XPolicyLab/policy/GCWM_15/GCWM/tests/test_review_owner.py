"""Execution reviews should follow the dispatched action across plan changes."""

import json
from types import SimpleNamespace

import pytest

from GCWM._backend import CallRecord, Ledger
from GCWM.arms import ArmResult, ArmToolkit
from GCWM.execution_review import MILESTONE_PROMPT, REVIEW_PROMPT, reviewed_plan
from GCWM.grasp_review import changed_grasp
from GCWM.openai_runtime import run_openai_agent


def plan(active=1):
    items = [
        {"id": 1, "target": "fork", "evidence": "fork in tray"},
        {"id": 2, "target": "spoon", "evidence": "spoon in cup"},
    ]
    item = items[active - 1]
    return dict(goal="sort utensils", milestones=items, milestone_id=active,
                milestone_target=item["target"], milestone_hint=item["target"],
                milestone_evidence=item["evidence"])


def motion(*checks, step=32):
    args = {"left": {"xyz": [0, 0, 1]}, "right": {"hold": True}}
    if any(arm in ("right", "both") for arm, _, _ in checks):
        args["right"] = {"xyz": [1, 0, 1]}
    rows = [dict(arm=arm, id=mid, status=status) for arm, mid, status in checks]
    return CallRecord(0, "move_both", args, 0, 1, True, True,
                      summary=dict(step=step, milestone_checks=rows))


def test_slip_is_saved_and_recalled_only_for_the_acting_arm(tmp_path, monkeypatch):
    ledger = Ledger()
    robot = SimpleNamespace(_ledger=ledger, _reported_success=lambda: False)
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work")
    active = 1
    actions = iter(["lift", "retry", "spoon", "fork", "finish"])
    feedback, reviews = [], []

    def execute(name, args):
        nonlocal active
        action = args["code"]
        if action in ("lift", "retry"):
            step = 32 if action == "lift" else 34
            record = motion(("left", 2, "passed"), step=step)
            call = ledger.open(record.tool, record.kwargs, stateful=True)
            call.summary = record.summary
            return ArmResult({"motion_pause": {"step": step, "action": record.tool,
                                               "reason": "left gripper opening narrowed"}})
        if name == "finish":
            toolkit.finish = {"status": "success"}
        else:
            active = 2 if action == "spoon" else 1
        return ArmResult({})

    def post(url, body, timeout):
        if "tools" in body:
            previous = [m for m in body["messages"] if m["role"] == "tool"]
            if previous:
                feedback.append(json.loads(previous[-1]["content"]))
            action = next(actions)
            fn = {"name": "finish" if action == "finish" else "python",
                  "arguments": json.dumps({"code": action})}
            reply = {"tool_calls": [{"id": action, "type": "function", "function": fn}]}
        else:
            reviews.append(json.loads(body["messages"][1]["content"][0]["text"]))
            failure = dict(approach="lift by tip", evidence="spoon fell", retry_if="new contact")
            reply = {"content": json.dumps({"advice": "check contact", "failure": failure})}
        return 200, {"choices": [{"message": reply}]}

    monkeypatch.setattr(toolkit, "execute_tool", execute)
    run_openai_agent("sort", [], toolkit, model="offline", base_url="offline", api_key=None,
                     max_turns=6, budget_s=60, out_dir=tmp_path / "run", transport=post,
                     execution_reviewer=True, review_plan=lambda: plan(active))
    assert [r["milestone_id"] for r in reviews] == [2, 2]
    assert reviews[0]["milestone"] == reviews[0]["milestone_target"] == "spoon"
    assert reviews[0]["expected_evidence"] == "spoon in cup"
    assert reviews[1]["prior_failures"] == {"32": "lift by tip"}
    assert feedback[2]["prior_failed_approaches"]["milestone_id"] == 2
    assert "prior_failed_approaches" not in feedback[3]
    memory = json.loads((toolkit.workspace / "harness/failed_approaches.json").read_text())
    assert list(memory) == ["2"]
    assert memory["2"][0]["attempts"] == 2 and memory["2"][0]["last_step"] == 34


@pytest.mark.parametrize("arm", ["left", "both"])
def test_action_binding_survives_plan_switch_and_ignores_later_motion(arm):
    records = [motion((arm, 2, "needs_verification")), motion(("left", 1, "failed"), step=33)]
    review = reviewed_plan(ArmResult({}), 32, plan(2), plan(), records)
    assert review["milestone_id"] == 2 and review["milestone_evidence"] == "spoon in cup"


def test_explicit_failure_takes_priority_but_conflicting_failures_are_unassigned():
    context = {"source": {"native_step": 32}, "milestone": {"id": 2, "issue": "failed"}}
    result = ArmResult({}, image_contexts=[context])
    review = reviewed_plan(result, 32, plan(), plan(), [motion(("left", 1, "passed"))])
    assert review["milestone_id"] == 2 and review["milestone_target"] == "spoon"
    conflict = reviewed_plan(result, 32, plan(), plan(), [motion(("left", 1, "failed"))])
    assert conflict == {"goal": "sort utensils"}


@pytest.mark.parametrize("record", [
    motion(("left", 2, "not_executed")),
    motion(("left", 2, "passed"), ("right", 1, "needs_verification")),
])
def test_missing_or_ambiguous_action_owner_does_not_default_to_active_id(record):
    assert reviewed_plan(ArmResult({}), 32, plan(), plan(), [record]) == {"goal": "sort utensils"}


def test_pause_without_step_cannot_borrow_last_motion():
    result = ArmResult({"motion_pause": {"action": "python", "step": None}})
    review = reviewed_plan(result, 32, plan(), plan(), [motion(("left", 2, "passed"))])
    assert review == {"goal": "sort utensils"}


def test_partial_recording_cannot_identify_a_unique_owner():
    record = motion(("left", 2, "passed"), ("right", 1, "passed"))
    record.summary["milestone_checks"].pop()
    record.summary["recording_error"] = "OSError"
    assert reviewed_plan(ArmResult({}), 32, plan(), plan(), [record]) == {"goal": "sort utensils"}


def test_legacy_single_arm_review_requires_stable_plan():
    record = motion(("left", 2, "passed"))
    del record.summary["milestone_checks"]
    assert reviewed_plan(ArmResult({}), 32, plan(), plan(), [record]) == plan()
    assert reviewed_plan(ArmResult({}), 32, plan(2), plan(), [record]) == {"goal": "sort utensils"}


def test_review_guidance_preserves_contact_and_checks_the_requested_gripper():
    for prompt in (REVIEW_PROMPT, MILESTONE_PROMPT):
        assert "Check existing views first" in prompt
        assert "only for a hidden precision contact" in prompt and "empty and unassigned" in prompt
    assert "aligned or in contact" in REVIEW_PROMPT
    assert "loaded wrist" in REVIEW_PROMPT
    assert "left_gripper" in MILESTONE_PROMPT and "right_gripper" in MILESTONE_PROMPT
    assert "full opening" in MILESTONE_PROMPT and "80%" not in MILESTONE_PROMPT


def _jaw_change(*, both=False, failed=False, shared=False):
    """Left jaw closes on step 1. Step 2 only commands the right side, or waits."""
    ledger = Ledger()
    jaws = {"left_ee_joint_state": [.20], "right_ee_joint_state": [.20]}
    final = {"left_ee_joint_state": [.08], "right_ee_joint_state": [.08 if both else .20]}
    capture = SimpleNamespace(records=[{}, dict(state=jaws), dict(state=final)])

    def check(record):
        return changed_grasp(capture, ledger.records, record.summary["step"], {})

    ledger.set_context(cell=1, check_motion=check)
    if both:
        both_close = dict(left=dict(gripper=1), right=dict(gripper=1))
        close = ledger.open("move_both", both_close, stateful=True)
        owners = [("both", 1)] if shared else [("left", 1), ("right", 2)]
    else:
        close = ledger.open("grip", dict(arm="left", gripper=1), stateful=True)
        owners = [("left", 1)]
    close.summary.update(step=1, steps_used=3)
    ledger.commit(close)
    close.summary["milestone_checks"] = [
        dict(id=mid, arm=arm, status="needs_verification") for arm, mid in owners
    ]
    if both:
        move = ledger.open("wait", dict(steps=2), stateful=True)
    else:
        move = ledger.open("move_pose", dict(arm="right", xyz=[.25, -.15, .95]), stateful=True)
    move.summary.update(step=2, steps_used=2, reached=not failed)
    if failed:
        move.summary["reason"] = "obstructed"
    ledger.commit(move)
    move.summary["milestone_checks"] = [dict(arm=None if both else "right", id=2,
                                             status="failed" if failed else "passed")]
    return ledger


def test_passive_hand_change_binds_review_and_memory_to_closure(tmp_path, monkeypatch):
    ledger = _jaw_change()
    assert ledger.records[-1].summary["grasp_changes"] == {"left": 1}
    pause = ledger.motion_pause
    assert "left gripper opening narrowed" in pause["reason"]
    robot = SimpleNamespace(_ledger=ledger, _reported_success=lambda: False)
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work")
    actions = iter(["python", "finish"])
    requests = []

    def execute(name, args):
        if name == "finish":
            toolkit.finish = {"status": "success"}
            return ArmResult({})
        return ArmResult({"motion_pause": {**pause, "reason": "changed grip"}})

    def post(url, body, timeout):
        if "tools" in body:
            name = next(actions)
            fn = {"name": name, "arguments": json.dumps({"code": "move"})}
            reply = {"tool_calls": [{"id": name, "type": "function", "function": fn}]}
        else:
            requests.append(json.loads(body["messages"][1]["content"][0]["text"]))
            failure = dict(approach="hold fork", evidence="fork slipped", retry_if="new contact")
            reply = {"content": json.dumps({"advice": "inspect fork", "failure": failure})}
        return 200, {"choices": [{"message": reply}]}

    monkeypatch.setattr(toolkit, "execute_tool", execute)
    run_openai_agent("sort", [], toolkit, model="offline", base_url="offline", api_key=None,
                     max_turns=3, budget_s=60, out_dir=tmp_path / "run", transport=post,
                     execution_reviewer=True, review_plan=lambda: plan(2))
    assert [(r["milestone_id"], r["milestone_target"]) for r in requests] == [(1, "fork")]
    memory = json.loads((toolkit.workspace / "harness/failed_approaches.json").read_text())
    assert list(memory) == ["1"] and memory["1"][0]["step"] == 2


@pytest.mark.parametrize("case", ["absent", "unbound", "unrecorded", "wrong_hand", "not_executed"])
def test_passive_slip_with_unreliable_closure_is_unassigned(case):
    records = _jaw_change().records
    closure = records[0].summary
    if case == "absent":
        records.pop(0)
    elif case == "unbound":
        del closure["milestone_checks"]
    elif case == "unrecorded":
        closure["recording_error"] = "OSError"
    elif case == "wrong_hand":
        closure["milestone_checks"][0]["arm"] = "right"
    else:
        closure["milestone_checks"][0]["status"] = "not_executed"
    assert reviewed_plan(ArmResult({}), 2, plan(2), plan(2), records) == {"goal": "sort utensils"}


def test_simultaneous_motion_failure_and_opposite_slip_preserve_pause_but_no_owner():
    ledger = _jaw_change(failed=True)
    assert ledger.motion_pause["reason"] == "obstructed"
    assert ledger.records[-1].summary["grasp_changes"] == {"left": 1}
    target = reviewed_plan(ArmResult({}), 2, plan(2), plan(2), ledger.records)
    assert target == {"goal": "sort utensils"}


@pytest.mark.parametrize("shared", [False, True])
def test_simultaneous_jaw_changes_need_one_shared_owner(shared):
    records = _jaw_change(both=True, shared=shared).records
    assert records[-1].summary["grasp_changes"] == {"left": 1, "right": 1}
    target = reviewed_plan(ArmResult({}), 2, plan(2), plan(2), records)
    assert target.get("milestone_id") == (1 if shared else None)


def test_affected_moving_arm_keeps_current_action_binding():
    records = _jaw_change().records
    records[-1] = motion(("left", 2, "passed"), ("right", 1, "passed"), step=2)
    records[-1].summary["grasp_changes"] = {"left": 1}
    assert reviewed_plan(ArmResult({}), 2, plan(1), plan(1), records)["milestone_id"] == 2
    assert "orientation and support" in MILESTONE_PROMPT
