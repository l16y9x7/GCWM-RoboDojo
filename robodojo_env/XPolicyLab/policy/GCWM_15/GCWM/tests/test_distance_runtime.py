"""Exercise distance evidence through real milestone reviews without external services."""
import json
from types import SimpleNamespace

import pytest

from GCWM import measurements, review_vision
from GCWM.arms import ArmToolkit
from GCWM.evidence import MilestoneRecorder
from GCWM.harness import seed_workspace
from GCWM.openai_runtime import run_openai_agent
from GCWM.play import _use_workspace

from .test_views import robot  # noqa: F401


@pytest.mark.parametrize(("entry", "case", "approved"), [
    ("verify.check", "unknown", False),
    ("verify.check", "touching", False),
    ("verify.check", "missing", False),
    ("verify.check", "valid", True),
    ("verify.check", "recheck_unknown", False),
    ("verify.check", "other_axis_unknown", True),
    ("verify.check", "reuse", True),
    ("plan.mark", "unknown", False),
    ("plan.mark", "valid", True),
    ("verify.check", "plain", True),
])
def test_distance_review_controls_milestone_completion(robot, tmp_path, monkeypatch,  # noqa: F811
                                                      entry, case, approved):
    work, run = tmp_path / "workspace", tmp_path / "run"
    seed_workspace(work)
    toolkit = ArmToolkit(robot, workspace=work, images="on-sim-step", feedback="pure")
    recorder = MilestoneRecorder(robot, work, run)
    toolkit.milestone_recorder, toolkit.image_context_provider = recorder, recorder.drain
    state = SimpleNamespace(step=1, truncated=False, arm=lambda side: SimpleNamespace(gripper=1.0))
    monkeypatch.setattr(robot, "state", lambda: state)
    monkeypatch.setattr(robot, "_latest_state", lambda: state)
    monkeypatch.setattr(robot, "_summary_dict", lambda: {"step": 1, "truncated": False})
    target = ("Released part on the table" if case == "plain" else
              "Released part with a 2–6 cm edge gap")
    check = ("verify.check(1, ok=True, evidence='Stable after release and withdrawal')"
             if entry == "verify.check" else
             "plan.mark(1, 'completed', note='Stable after release and withdrawal')")
    marks = {"cam_head": [[203, 322], [178, 322]], "cam_left_wrist": [[475, 320], [415, 324]]}
    if case == "reuse":
        monkeypatch.setattr(robot, "_view", lambda camera, step: object())
        monkeypatch.setattr(measurements, "measure_gap", lambda *args, **kwargs: dict(
            status="measured", gap_m=.03585, error_m=.00504, cameras=list(marks),
            direction=[0, 1, 0], pixel_error_px=2., max_reprojection_error_px=1.49,
        ))
        # Only the host record should reach the reviewer, even if the actor edits its copy.
        check = (f"m = robo.approach_gap({marks!r}, [0, 1, 0], step=1)\n"
                 f"m['gap_m'] = .120\n{check}")
    code = ("import harness\nplan = harness.Plan()\nverify = harness.Verify()\n"
            f"plan.add_milestone(target={target!r})\n{check}")
    axes = [] if case in ("missing", "plain", "reuse") else [[0, 1, 0]]
    if case in ("recheck_unknown", "other_axis_unknown"):
        axes.append([1, 0, 0] if case == "other_axis_unknown" else [0, 1, 0])
    actor, contexts, results = [], [], []

    def execute(robo, name, args, step, *, remaining):
        assert name == "approach_gap"
        result = dict(step=step, cameras=list(args["views"]), direction=args["direction"],
                      pixel_error_px=2.0)
        if case == "unknown" or (case == "recheck_unknown" and results):
            result.update(status="unknown", reason="Weak parallax or disagreeing pixel matches",
                          max_reprojection_error_px=14.68)
        elif args["direction"] == [1, 0, 0]:
            result.update(status="unknown", reason="Gap is within the estimated pixel error",
                          gap_m=.00061, error_m=.00255, max_reprojection_error_px=1.49)
        else:
            gap, error = (.050, .010) if case == "touching" else (.03585, .00504)
            result.update(status="measured", gap_m=gap, error_m=error,
                          max_reprojection_error_px=1.49)
        return result, []

    monkeypatch.setattr(review_vision, "execute", execute)

    def call(name, **kwargs):
        return {"content": "", "tool_calls": [{"id": f"{name}{len(results)}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(kwargs)}}]}

    def post(url, body, timeout):
        messages = body["messages"]
        if body["model"] == "actor":
            actor.append([json.loads(m["content"]) for m in messages if m["role"] == "tool"])
            message = call("python", code=code) if len(actor) == 1 else {"content": ""}
        else:
            if not contexts:
                contexts.append(json.loads(messages[-1]["content"][0]["text"]))
            results[:] = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            if len(results) < len(axes):
                message = call("approach_gap", direction=axes[len(results)], views=marks)
            else:
                decision = dict(verdict="approved", reason="Placement confirmed.",
                                maintain=["left_open"])
                if axes:
                    decision["distance_refs"] = ["r1"]
                elif case == "reuse":
                    decision["distance_refs"] = ["a0"]
                message = {"content": json.dumps(decision)}
        return 200, {"choices": [{"message": message}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    with _use_workspace(work):
        import harness.events
        harness.events.bind(recorder)
        stats = run_openai_agent(
            "task", [], toolkit, model="actor", base_url="offline", api_key=None,
            execution_reviewer_model="reviewer", out_dir=run, transport=post,
            max_turns=3, budget_s=120, should_stop=lambda: len(actor) >= 2,
        )

    assert stats["milestone_review_requests"] == 1 + len(axes)
    assert bool(contexts[0].get("distance_limits")) == (case != "plain")
    assert [result["ref"] for result in results] == [f"r{i+1}" for i in range(len(axes))]
    report, = actor[-1][0]["milestone_reviews"]
    item, = json.loads((work / "harness/plan.json").read_text(encoding="utf8"))["milestones"]
    expected = "approved" if approved else "insufficient_evidence"
    assert report["verdict"] == item["acceptance"]["verdict"] == expected
    assert item["status"] == ("completed" if approved else "active")
    assert bool(recorder.pending_acceptance()) is not approved
    if approved:
        assert report["maintain"] == ["left_open"]
        if case == "reuse":
            evidence, = contexts[0]["current_rgb_measurements"]
            assert evidence["measurement_id"] == 0 and evidence["ref"] == "a0"
            assert evidence["gap_m"] == .03585 and evidence["error_m"] == .00504
            assert report["distance_checks"][0]["ref"] == "a0"
    else:
        assert report["next_check"] and "maintain" not in report
        assert "maintain" not in item["acceptance"]
