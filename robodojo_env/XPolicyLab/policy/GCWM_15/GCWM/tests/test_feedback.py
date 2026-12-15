"""Only exact structured echoes may be compacted; diagnostics remain intact."""

import ast
import json

from GCWM.feedback import compact_display, compact_feedback_output


def test_compact_display_preserves_literal_values_order_and_precision():
    data = {"step": 11, "measurement_id": "g11: A, B", "error": 0.0030000000000000005,
            "pairs": [(-0.0, 1e-13), (2, None)], "reason": "can't fit: [1, 2], try \"b, c\""}
    compact = compact_display(repr(data))
    assert len(compact) < len(repr(data))
    assert repr(ast.literal_eval(compact)) == repr(data)
    assert "0.0030000000000000005" in compact
    assert compact_display(compact) == compact
    assert json.loads(compact_display(json.dumps(data))) == json.loads(json.dumps(data))


def test_compact_display_keeps_prose_comments_and_incomplete_output():
    text = "blocked: first, second\n左腕 [1, 2, 3] # keep label: a, b\n"
    assert compact_display(text) == text.replace("[1, 2, 3]", "[1,2,3]")
    for extra in ("\n[1, 2", "\n[1, 2)", "\n'broken string, end", "\n  '''unfinished"):
        assert compact_display(text + extra) == text + extra


def test_printed_verification_keeps_claim_and_checkpoint_but_references_same_acceptance():
    review = {"milestone_id": 3, "step": 87, "verdict": "insufficient_evidence",
              "reason": "Need the earlier view.", "next_check": "Show the before panel."}
    record = {"milestone": "Both objects placed", "milestone_id": 3, "ok": None,
              "plan_status": "active", "evidence": "The actor's placement claim.",
              "acceptance": review, "checkpoint": {"id": "checkpoint_0003"}}
    printed = repr(record) + "\n"
    reply = {"milestone_reviews": [review], "stdout": printed, "value": repr(record)}
    actual = compact_feedback_output(reply)
    expected = {**record, "acceptance": "see milestone_reviews[0]"}
    assert ast.literal_eval(actual["stdout"]) == expected
    assert ast.literal_eval(actual["value"]) == expected
    assert actual["stdout"].endswith("\n")
    assert reply["stdout"] == printed and record["acceptance"] == review


def test_standalone_python_json_and_pretty_printed_duplicates_are_removed():
    review = {"milestone_id": 2, "verdict": "approved", "reason": "Both are clear."}
    motion = {"action": "move_both", "reached": True, "arms": {"left": {"opening": 0.04}}}
    for printed in (repr(review), json.dumps(review), json.dumps([review], indent=2),
                    repr(motion), json.dumps(motion, indent=2)):
        actual = compact_feedback_output({"milestone_reviews": [review], "motion": motion,
                                          "stdout": printed + "\n", "value": printed})
        assert actual["stdout"] == ""
        assert "value" not in actual
        assert actual["milestone_reviews"] == [review] and actual["motion"] == motion


def test_notice_echo_is_compacted_without_losing_distinct_evidence():
    notice = {"milestone_id": 2, "status": "already_completed", "ok": None, "previous_approval_step": 8}
    extra = {**notice, "my_measurement": 0.002}
    actual = compact_feedback_output({"milestone_notices": [notice], "value": repr([notice]),
                                      "stdout": repr(notice) + "\n" + repr(extra) + "\n"})
    assert actual == {"milestone_notices": [notice], "stdout": repr(extra) + "\n"}


def test_mixed_output_keeps_custom_diagnostics_errors_and_extra_fields():
    motion = {"action": "move_to", "reached": False, "reason": "blocked"}
    richer = {**motion, "my_measurement": 0.008}
    stdout = ("chosen left arm\n" + repr(motion) + "\n" + repr(richer) + "\n"
              "motion: " + repr(motion) + "\nMoveResult(reached=False, reason='blocked')\n")
    actual = compact_feedback_output({"motion": motion, "stdout": stdout,
                                      "stderr": "warning\n", "error": "a later exception"})
    assert actual["stdout"] == stdout.replace(repr(motion) + "\n", "", 1)
    assert actual["stderr"] == "warning\n" and actual["error"] == "a later exception"


def test_no_rewrite_when_review_changed_or_type_differs_or_literal_is_incomplete():
    review = {"milestone_id": 2, "verdict": "approved", "step": 10}
    motion = {"action": "move_to", "reached": True}
    examples = [repr({"acceptance": {**review, "step": 9}}),
                repr({**motion, "reached": 1}), repr(review)[:-3] + "...",
                repr(motion) + " # compare against next action",
                repr(motion) + "\n# compare against next action",
                "{\"acceptance\": " + json.dumps(review) + ",\nextra diagnostics\n}"]
    for printed in examples:
        reply = {"milestone_reviews": [review], "motion": motion, "stdout": printed, "value": printed}
        assert compact_feedback_output(reply) == reply


def test_no_automatic_feedback_means_output_stays_untouched():
    reply = {"stdout": "{'verdict': 'approved'}\n", "value": "{'reached': True}"}
    assert compact_feedback_output(reply) is reply


def test_inventory_echo_preserves_plan_and_other_output():
    ids = {"far part": "O1", "near part": "O2"}
    aliases = {"base": "O1"}
    plan = [{"id": 1, "refs": ["O1", "O2"]}]
    notice = {"snapshot_id": "v4", "objects": ids, "aliases": aliases}
    for printed in [repr(ids), json.dumps(ids), repr(aliases)]:
        payload = dict(scene_memory=notice, value=printed, stdout=printed + "\n")
        assert compact_feedback_output(payload) == dict(scene_memory=notice, stdout="")
        assert payload["value"] == printed
    for header in ("scene\n", "## Goal\n\nKeep both parts visible.\n"):
        out = f"{header}{ids} {plan}\n"
        assert compact_feedback_output(dict(scene_memory=notice, stdout=out))["stdout"] == header + f"{plan}\n"
        out = f"{header}{ids}\n{plan}\n"
        assert compact_feedback_output(dict(scene_memory=notice, stdout=out))["stdout"] == header + f"{plan}\n"
    for out in (f"labels: {ids}\n", f"{ids} [truncated", f"{ids} from last step", str({**ids, "new": "O3"})):
        assert compact_feedback_output(dict(scene_memory=notice, stdout=out))["stdout"] == out
    assert compact_feedback_output(dict(scene_memory={"aliases": aliases}, value=repr(ids)))["value"] == repr(ids)


def test_nested_custom_and_mixed_multiline_output_is_not_partially_removed():
    motion = {"action": "move_to", "reached": True}
    printed = json.dumps({"my_history": [motion]}, indent=2) + "\n"
    for stdout in (printed, "debug history\n" + printed):
        reply = {"motion": motion, "stdout": stdout}
        assert compact_feedback_output(reply) == reply
