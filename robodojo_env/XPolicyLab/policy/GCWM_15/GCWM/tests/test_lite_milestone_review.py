"""One-shot independent goal checks in the real Lite loop with an offline gateway."""

import json
from pathlib import Path

import pytest

from GCWM.hosts.robodojo_cell import Cell
from GCWM.lite_review import build_messages, evidence, merge_decision, numeric_history, parse_reply, valid_pairs
from GCWM.play import play_episode

from .test_lite_review import _actor
from .test_scene_play import _Loopback
from .test_distance_review import gap


SETUP = """import harness
p, v = harness.Plan(), harness.Verify()
obj = robo.objects(['block'])['block']
def goal(name, critical=True):
    return p.add_milestone(target=name, evidence="PRIVATE_CRITERION", refs=[obj], critical=critical)['id']
def claim(mid):
    print(v.check(mid,ok=True,evidence="PRIVATE_CLAIM"))
goal('Left gripper open beside the block')
p.set_next(1)
"""
YES = dict(verdict="approved", reason="Head view shows the open fingers beside the block.")
NO = dict(verdict="not_met", reason="Not fully open.", counterevidence="Left wrist shows closed fingers.",
          next_check="Check the actual jaw opening.")


def run(tmp_path, scripts, responses, *, budget=3):
    turns = [("python", dict(code=script)) for script in scripts]
    turns.append(("finish", {"status": "success", "summary": "done"}))
    feedback, reviews = [], []
    options = _actor(turns, feedback)
    actor = options["transport"]
    if budget is not None:
        options["lite_milestone_reviews"] = budget

    def gateway(url, body, timeout):
        if body.get("model") == "actor":
            return actor(url, body, timeout)
        reviews.append(body)
        response = responses[len(reviews) - 1]
        if isinstance(response, Exception):
            raise response
        if isinstance(response, int):
            return response, {"error": {"message": "test"}}
        return 200, dict(
            model="resolved-model", id="resp-local", request_id="req-local",
            usage=dict(prompt_tokens=120, completion_tokens=12, prompt_tokens_details=dict(cached_tokens=30)),
            choices=[dict(message=dict(content=json.dumps(response)), finish_reason="stop")])

    result = play_episode(
        Cell(suite="arx_x5", task="local", seed=0, max_episode_steps=40), tmp_path,
        model="actor", base_url="offline", api_key_env="GCWM_TEST_UNUSED", budget_s=60,
        max_turns=len(turns), max_attempts=1, feedback="pure",
        boot_options={"env_only": True, "bridge": _Loopback(), "audit_dir": ""},
        openai_options=dict(options, transport=gateway,
                            execution_reviewer_reasoning_effort="low", execution_reviewer_max_tokens=600),
    )
    stats = result["generation"]
    assert not stats["errors"] and result["error"] is None
    assert result["finish"] and result["finish"]["status"] == "success", feedback
    assert len(reviews) == stats["milestone_review_requests"] == len(responses)
    assert stats["requests"] == len(turns) + len(responses)
    assert not stats["review_requests"] and not stats["give_up_requests"]
    events = [json.loads(l) for l in (tmp_path / "openai_events.jsonl").read_text("utf8").splitlines()]
    checks = [json.loads(l)["milestone"]["verification"] for l in
              (tmp_path / "milestones/checks.jsonl").read_text("utf8").splitlines()]
    return feedback, reviews, stats, events, [c["acceptance"] for c in checks if c and "acceptance" in c]


def test_only_positive_critical_after_local_checks_and_capped(tmp_path):
    scripts = [
        SETUP + "v.check(1,ok=False,evidence='not yet')",
        "v.check(1,ok=True,evidence='test',checks=[dict(measurement_id=999,max_m=.01)])",
        "claim(goal('Initial positioning', False))",
        "robo.set_gripper('left',robo.OPEN)",
        "claim(1)",
        "claim(1)",
        "claim(goal('Second goal'))",
        "claim(goal('Third goal'))",
        "claim(goal('Fourth goal'))",
    ]
    feedback, reviews, stats, events, checks = run(tmp_path, scripts, [YES, YES, YES])
    assert [i for i, f in enumerate(feedback) if "milestone_reviews" in f] == [4, 6, 7]
    assert checks[0]["verdict"] == "insufficient_evidence"
    assert checks[-1]["source"] == "policy_self_check"
    assert all("tools" not in r and r["model"] == "reviewer" and r["max_tokens"] == 600 for r in reviews)
    assert all(r["reasoning_effort"] == "low" for r in reviews)
    assert not any("PRIVATE_" in json.dumps(r) for r in reviews)
    context = json.loads(reviews[0]["messages"][-1]["content"][0]["text"])
    assert context["target"] == "Left gripper open beside the block" and "recent_actions" in context
    assert "claim" not in context and "goal" not in context
    assert stats["input_tokens"] == 360 and stats["output_tokens"] == 36
    logs = [e for e in events if e["type"] == "request" and e.get("role") == "milestone_verifier"]
    assert len(logs) == 3
    assert all(r["request_id"] == "req-local" and r["response_model"] == "resolved-model" for r in logs)
    assert [e["review_id"] for e in logs] == [c["independent_review"]["review_id"] for c in checks
                                              if "independent_review" in c]
    ids = [json.loads(l) for l in (tmp_path / "request_log/request_ids.jsonl").read_text("utf8").splitlines()]
    indexed = [row for row in ids if row["role"] == "milestone_verifier"]
    assert [row["review_id"] for row in indexed] == [row["review_id"] for row in logs]
    assert all(row["response_model"] == "resolved-model" and row["cached"] == 30 for row in indexed)
    assert logs[0]["usage"]["cached"] == 30
    assert any(e.get("reason") == "episode_limit" for e in events)


def test_negative_reused_until_evidence_changes_then_actor_controls_recovery(tmp_path):
    scripts = [SETUP + "r=v.check(1,ok=True,evidence='yes')\n"
               "r['acceptance']['independent_review']['verdict']='approved'",
               "p.mark(1,'completed',note='new claim')", "robo.wait(1)", "claim(1)"]
    feedback, _, _, events, checks = run(tmp_path, scripts, [NO])
    assert feedback[0]["milestone_reviews"][0]["verdict"] == "not_met"
    assert feedback[1]["milestone_reviews"][0]["reused"]
    assert feedback[1]["milestone_reviews"][0]["verdict"] == "not_met"
    assert checks[0]["reason"] == NO["counterevidence"] and checks[0]["verdict"] == "not_met"
    assert checks[-1]["source"] == "policy_self_check" and checks[-1]["verdict"] == "approved"
    assert any(e.get("reason") == "already_reviewed" for e in events)


@pytest.mark.parametrize("reply,verdict", [
    (dict(verdict="insufficient_evidence", reason="Occlusion."), "insufficient_evidence"),
    (dict(verdict="not_met", reason="I can't tell."), "insufficient_evidence"),
    ({"bad": "verdict"}, "unavailable"), (503, "unavailable"), (TimeoutError(), "unavailable"),
])
def test_uncertainty_or_gateway_failure_is_advisory_and_never_an_expert_approval(tmp_path, reply, verdict):
    feedback, _, _, events, checks = run(tmp_path, [SETUP + "claim(1)"], [reply])
    assert checks[0]["source"] == "policy_self_check" and checks[0]["verdict"] == "approved"
    assert checks[0]["independent_review"]["verdict"] == verdict
    advice = feedback[0]["milestone_reviews"][0]
    assert advice["verdict"] == verdict
    if verdict == "unavailable":
        assert any(e["type"] == "milestone_review_unavailable" for e in events)
    else:
        assert advice["next_check"] and advice["advisory"]


@pytest.mark.parametrize("budget", [None, 0], ids=["omitted", "explicit_zero"])
def test_zero_limit_leaves_the_single_actor_path_unchanged(tmp_path, budget):
    feedback, _, stats, events, checks = run(
        tmp_path, [SETUP + "claim(1)", "p.mark(goal('Second goal'),'completed',note='visible')"], [], budget=budget)
    assert len(checks) == 2
    assert all(c["source"] == "policy_self_check" and "independent_review" not in c for c in checks)
    assert all("milestone_reviews" not in f for f in feedback)
    assert stats["models"] == ["actor"]
    assert not any(e.get("role") == "milestone_verifier" or e["type"].startswith("milestone_review_") for e in events)


def test_lite_deployment_keeps_independent_checks_opt_in():
    import yaml

    deploy = Path(__file__).resolve().parents[3] / "GCWM_15_Lite" / "deploy.yml"
    config = yaml.safe_load(deploy.read_text(encoding="utf8"))
    assert config["policy_name"] == "GCWM_15_Lite"
    value = config["openai_options"].get("lite_milestone_reviews", 0)
    assert type(value) is int and value == 0


def test_input_keeps_real_views_and_action_feedback_only():
    records = [
        dict(tool="move_both", stateful=True, summary=dict(
            step=5, blocked=True, reason="PRIVATE_RECOMMENDATION", arms={"left": dict(opening=.4)})),
        dict(tool="approach_gap", stateful=False, index=1, ok=True, args=dict(goal_id=1, source="projection"),
             summary=dict(step=5, gap_m=.001)),
        dict(tool="approach_gap", stateful=False, index=2, ok=True, args=dict(goal_id=2),
             summary=dict(step=5, gap_m=.002)),
    ]
    facts = evidence(records, 5, 1)
    assert not facts["measurements"] and facts["actions"][0]["blocked"]
    frames = [(4, {"cam_head": b"past"}), (5, {"cam_head": b"view", "cam_left_wrist": b"wrist"})]
    messages = build_messages(task="task", target="target", step=5, frames=frames, **facts)
    assert "PRIVATE_" not in json.dumps(messages)
    assert sum(p["type"] == "image_url" for p in messages[1]["content"]) == 3
    assert parse_reply(json.dumps(NO)) == NO


RAY = "(167, 322, 0.834) [0.00445008 0.05121944 0.834     ]"
FIT = "base 0.82 (array([0.012, -0.071]), np.float64(0.031))"


def test_numeric_history_is_bounded_calibrated_and_only_from_stationary_cells():
    target = "Body above base; no obstruction"
    history = [
        dict(cell=1, stdout=FIT),
        dict(cell=2, stdout=RAY, motion={"step": 4}),
        dict(cell=3, stdout=RAY, exception="bad cell"),
        dict(cell=4, stdout="same point " + RAY + "\n" + RAY.replace(".05121944", ".01234567")),
        dict(cell=5, stdout="PRIVATE_CLAIM\n{'verdict':'approved'}\n" + FIT),
        dict(cell=6, stdout=RAY + "\n0.809 [[168.43953464 321.71342579]\n [181.2 321.7]]"),
    ]
    rows = numeric_history(history, target)
    assert len(rows) == 2 and rows[1]["label"] == "base"
    assert rows[0] == dict(cell=6, head_rc=[167, 322], assumed_z_m=.834, xyz_m=[.00445008, .05121944, .834])
    assert "PRIVATE_" not in json.dumps(rows) and "approved" not in json.dumps(rows)
    lots = numeric_history([dict(cell=i, stdout=(RAY + "\n")*100) for i in range(7)], target)
    assert 0 < len(lots) <= 12 and sum(len(json.dumps(row)) for row in lots) <= 1024
    assert not numeric_history([dict(cell=0, stdout=RAY)] + [{}]*6, target)


@pytest.mark.parametrize("same_cell_move", [False, True])
def test_independent_review_sees_only_prior_measurements_at_the_current_endpoint(tmp_path, same_cell_move):
    scripts = [SETUP + f"print({RAY!r})\nprint('PRIVATE_CLAIM')",
               ("robo.wait(1)\n" if same_cell_move else "") + "print('PRIVATE_CURRENT')\nclaim(1)"]
    _, reviews, _, _, _ = run(tmp_path, scripts, [YES])
    context = json.loads(reviews[0]["messages"][-1]["content"][0]["text"])
    assert "PRIVATE_" not in json.dumps(context)
    if same_cell_move:
        assert "python_observations" not in context
    else:
        assert context["python_observations"][0]["head_rc"] == [167, 322]


def test_independent_advice_never_upgrades_a_failed_host_condition():
    decision = dict(verdict="not_met", source="policy_self_check", reason="Clearance violated.")
    assert merge_decision(decision, YES) == decision


def test_reversal_duplicate_ids_unknown_and_conflicting_pairs_are_not_new_observations():
    marks = {"head": [[1, 2], [10, 14]], "wrist": [[30, 40], [50, 60]]}
    first = gap(marks_rc=marks, measurement_id=1)
    reversed_pair = gap(marks_rc={k: v[::-1] for k, v in marks.items()}, measurement_id=2)
    previous = valid_pairs(7, [first])
    assert len(previous) == 1 and previous == valid_pairs(7, [first, reversed_pair])
    assert not valid_pairs(7, [dict(first, status="unknown"), dict(first, invalidated_reason="conflict"),
                                dict(first, precision_ok=False), dict(first, step=3), dict(first, marks_rc={})])


def test_same_endpoint_revision_and_unknown_do_not_override_counterevidence_but_new_fit_can(tmp_path, monkeypatch):
    from GCWM import measurements
    from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    monkeypatch.setattr(RobodojoOfficialColourRobot, "_view", lambda *args: object())
    fits = iter([dict(step=0, status="unknown", reason="Weak parallax"),
                 gap(step=0, cameras=["cam_head", "cam_left_wrist"])])
    monkeypatch.setattr(measurements, "measure_gap", lambda *a, **kw: next(fits))
    scripts = [
        SETUP + "claim(1)",
        "p.revise(1, target='Left gripper open beside the block ',reason='reworded')\nclaim(1)",
        "def look(i):\n"
        " robo.approach_gap({'cam_head':[[120+i,130],[160,130]],'cam_left_wrist':[[200+i,300],[300,300]]},"
        "[0,1,0],step=0)\nlook(0)\nclaim(1)",
        "look(20)\nclaim(1)",
    ]
    feedback, _, _, events, checks = run(tmp_path, scripts, [NO])
    assert [c["verdict"] for c in checks] == ["not_met", "not_met", "not_met", "approved"]
    assert all(feedback[i]["milestone_reviews"][0]["reused"] for i in (1, 2))
    assert any(e.get("reason") == "changed_evidence" for e in events)
    assert checks[-1]["source"] == "policy_self_check"


def test_advisory_and_full_reason_reach_verify_result_in_current_python_cell(tmp_path):
    reason = "Possible parallax. " * 24 + "Estimated interval straddles the limit."
    advice = dict(verdict="insufficient_evidence", reason=reason, next_check="Observe a second RGB view.")
    scripts = [SETUP + "v0=v.check(1,ok=True,evidence='ready')\n"
               "print(v0['accepted'], v0['advisory'], v0['reason'], v0['next_check'])"]
    feedback, _, _, _, checks = run(tmp_path, scripts, [advice])
    assert f"True True {reason} {advice['next_check']}" in feedback[0]["stdout"]
    assert checks[0]["independent_review"]["reason"] == reason
    assert checks[0]["source"] == "policy_self_check"
