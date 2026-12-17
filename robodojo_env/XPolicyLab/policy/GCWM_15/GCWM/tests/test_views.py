"""Exercise the native archive, the Python tool and actual request assembly offline."""
import base64
import inspect
import io
import json
from copy import deepcopy
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from GCWM._backend import CallRecord
from GCWM.arms import ArmResult, ArmToolkit
from GCWM.evidence import MilestoneRecorder
from GCWM.execution_review import review_messages, reviewed_plan
from GCWM.harness import seed_workspace
from GCWM.hosts.robodojo_native import NativeBackend, Steps
from GCWM.openai_runtime import _Transcript, run_openai_agent
from GCWM.play import build_prompt, build_prompt_parts
from GCWM.prompt import api_reference
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from GCWM.views import CAMERAS, _review_indices


def test_key_milestone_requests_evidence_before_finish(robot, tmp_path, monkeypatch):
    from GCWM.play import _use_workspace

    work, run = tmp_path / "workspace", tmp_path / "run"
    seed_workspace(work)
    tools = ArmToolkit(robot, workspace=work, images="on-sim-step", feedback="pure")
    recorder = MilestoneRecorder(robot, work, run)
    tools.milestone_recorder, tools.image_context_provider = recorder, recorder.drain
    monkeypatch.setattr(robot, "_summary_dict", lambda: {"step": 1, "truncated": False})
    monkeypatch.setattr(robot, "state", lambda: SimpleNamespace(step=1, truncated=False))
    actions = iter([
        ("python", {"code": "import harness\np=harness.Plan(); v=harness.Verify()\np.set_goal('Secure the load.')\np.add_milestone(target='load stable', evidence='edge supported')\nv.check_result(1, {'reached': True})"}),
        ("python", {"code": "for _ in range(2):\n    print(v.check(1, ok=True, evidence='appears stable'))"}),
        ("finish", {"status": "success", "summary": "looks done"}),
        ("python", {"code": "v.check(1, ok=True, evidence='edge visible', panels=[{'camera':'cam_right_wrist','step':1}])"}),
        ("python", {"code": "again = v.check(1, ok=True, evidence='a different claim')"}),
        ("python", {"code": "p.recheck(1, reason='support touched during withdrawal')"}),
        ("finish", {"status": "success", "summary": "previous approval"}),
        ("python", {"code": "v.check(1, ok=True, evidence='load stable in the live view after contact')"}),
        ("finish", {"status": "success", "summary": "edge checked"}),
    ])
    reviews, feedback, review_captions = [], [], []

    def post(url, body, timeout):
        if body["model"] != "offline-actor":
            assert body["model"] == "gpt-6.2-sol"
            instructions = body["messages"][0]["content"]
            assert "For a hidden edge, request a view that exposes it" in instructions
            assert "the same measurement from another view" in instructions
            assert "Recommend a regrasp only for a confirmed violation" in instructions
            reviews.append(body["messages"][-1]["content"])
            decision = ({"verdict": "insufficient_evidence", "reason": "Edge occluded.",
                         "next_check": "Show the right wrist."} if len(reviews) == 1 else
                        {"verdict": "approved", "reason": "Edge visibly supported."})
            message = {"content": json.dumps(decision)}
            usage = {"prompt_tokens": 12, "completion_tokens": 3}
        else:
            feedback[:] = [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]
            review_captions.extend(p["text"] for m in body["messages"] if m["role"] == "user"
                                   and isinstance(m.get("content"), list) for p in m["content"]
                                   if p.get("type") == "text" and p["text"].startswith("Milestone "))
            name, args = next(actions)
            message = {"content": "", "tool_calls": [{"id": str(len(feedback)), "type": "function",
                       "function": {"name": name, "arguments": json.dumps(args)}}]}
            usage = {"prompt_tokens": 20, "completion_tokens": 4}
        return 200, {"choices": [{"message": message}], "usage": usage}

    with _use_workspace(work):
        import harness.events
        harness.events.bind(recorder)
        stats = run_openai_agent("task", [], tools, model="offline-actor", base_url="offline", api_key=None,
                                 execution_reviewer_model="gpt-6.2-sol",
                                 max_turns=10, budget_s=120, out_dir=run, transport=post,
                                 review_plan=lambda: {"task_instruction": "Secure the load."})
    assert stats["milestone_review_requests"] == 3 and stats["review_requests"] == 0
    assert stats["input_tokens"] == 9 * 20 + 3 * 12
    assert [len(parts) for parts in reviews] == [2, 3, 2]  # text, live overview, optional close-up
    first = json.loads(reviews[0][0]["text"])
    assert first["task"] == "Secure the load." and "goal" not in first
    assert first["milestone"] == {"id": 1, "target": "load stable", "evidence": "edge supported", "status": "active"}
    assert recorder.context()["milestones"] == [dict(first["milestone"], status="completed")]
    assert any("Target — load stable" in caption for caption in review_captions)
    assert all(" | load stable | " not in caption for caption in review_captions)
    assert json.loads(reviews[-1][0]["text"])["disturbance_to_recheck"] == {
        "reason": "support touched during withdrawal", "step": 1}
    assert reviews[-1][1]["type"] == "image_url"
    assert "gpt-6.2-" not in json.dumps(feedback).lower()
    assert "gpt-6.2-" not in (work / "harness/plan.json").read_text().lower()
    assert feedback[1]["milestone_reviews"][0]["next_check"] == "Show the right wrist."
    assert feedback[1]["milestone_reviews"][1]["reused"] is True
    assert "appears stable" in feedback[1]["stdout"]
    assert "Edge occluded." not in feedback[1]["stdout"]
    assert "see milestone_reviews[" in feedback[1]["stdout"]
    assert feedback[2]["pending_milestones"] == [1]
    assert feedback[3]["milestone_reviews"][0]["verdict"] == "approved"
    assert any("Claim — edge visible" in caption and "Review — approved" in caption
               for caption in review_captions)
    assert all("Edge visibly supported." not in caption for caption in review_captions)
    assert "milestone_reviews" not in feedback[4]
    notice, = feedback[4]["milestone_notices"]
    assert notice["status"] == "already_completed" and notice["previous_approval_step"] == 1
    assert "a different claim" not in (run / "milestones/checks.jsonl").read_text(encoding="utf8")
    assert "milestone_notices" not in feedback[5] and recorder.review_notice is None
    assert feedback[6]["pending_milestones"] == [1]
    assert tools.finish["status"] == "success" and not recorder.pending_acceptance()
    assert [t["moved"] for t in tools.turns if t["tool"] == "finish"] == [False, False, True]
    events = [json.loads(line) for line in (run / "openai_events.jsonl").read_text().splitlines()]
    metered = [e for e in events if e.get("role") == "milestone_verifier"]
    assert [e["verdict"] for e in metered] == ["insufficient_evidence", "approved", "approved"]
    assert all(e["model"] == "gpt-6.2-sol" and e["usage"]["prompt"] == 12 for e in metered)


@pytest.mark.parametrize(("mode", "rounds"), [
    ("direct", 1), ("inspect", 3), ("over_limit", 3), ("forbidden", 1), ("write", 1),
])
def test_milestone_review_is_read_only_and_metered(robot, tmp_path, monkeypatch, mode, rounds):
    from GCWM.play import _use_workspace

    work, run = tmp_path / "workspace", tmp_path / "run"
    seed_workspace(work)
    toolkit = ArmToolkit(robot, workspace=work, images="on-sim-step", feedback="pure")
    recorder = MilestoneRecorder(robot, work, run)
    toolkit.milestone_recorder, toolkit.image_context_provider = recorder, recorder.drain
    monkeypatch.setattr(robot, "_summary_dict", lambda: {"step": 1, "truncated": False})
    monkeypatch.setattr(robot, "state", lambda: SimpleNamespace(step=1, truncated=False))
    dispatched = []
    monkeypatch.setattr(robot._backend, "execute_tool", lambda *args: dispatched.append(args))
    actor, reviews = [], []

    def call(key, name, **args):
        return {"content": "", "tool_calls": [{"id": key, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}]}

    def post(url, body, timeout):
        if body["model"] == "actor":
            actor.append(deepcopy(body))
            message = call("verify", "python", code=(
                "import harness\np=harness.Plan(); v=harness.Verify()\n"
                "p.add_milestone('secured', target='load stable')\n"
                "v.check(1, ok=True, evidence='appears stable')"
            )) if len(actor) == 1 else {"content": ""}
        else:
            reviews.append(deepcopy(body))
            n = len(reviews)
            if mode == "forbidden":
                message = call("unsafe", "move_to", arm="left", xyz=[0, 0, 1])
            elif mode == "write":
                message = call("unsafe", "python", code="open('review-write', 'w').close()")
            elif mode != "direct" and n == 1:
                message = call("inspect", "show", camera="cam_head")
            elif mode != "direct" and n == 2:
                message = call("measure", "calculate", expression="40 - 17")
            elif mode == "over_limit":
                message = call("extra", "show", camera="cam_right_wrist")
            else:
                message = {"content": json.dumps({"verdict": "approved", "reason": "Stable support visible."})}
        return 200, {"id": f"resp_{len(actor) + len(reviews)}", "choices": [{"message": message}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                               "prompt_tokens_details": {"cached_tokens": 4}}}

    with _use_workspace(work):
        import harness.events
        harness.events.bind(recorder)
        stats = run_openai_agent("task", [], toolkit, model="actor", base_url="offline", api_key=None,
                                 execution_reviewer_model="reviewer", out_dir=run, transport=post,
                                 max_turns=3, budget_s=120, should_stop=lambda: len(actor) >= 2)

    assert len(actor) == 2 and not dispatched and not robot._ledger.records
    assert not (work / "review-write").exists()
    assert len(reviews) == stats["milestone_review_requests"] == rounds
    assert stats["requests"] == rounds + 2 and stats["review_requests"] == 0
    assert stats["input_tokens"] == (rounds + 2) * 10
    assert stats["cached_input_tokens"] == (rounds + 2) * 4
    assert stats["output_tokens"] == (rounds + 2) * 2
    names = {tool["function"]["name"] for tool in reviews[0]["tools"]}
    assert {"show", "calculate", "locate", "triangulate", "approach_gap"} <= names
    assert not names.intersection({"python", "move_to", "move_both", "set_gripper", "finish"})
    events = [json.loads(line) for line in (run / "openai_events.jsonl").read_text().splitlines()]
    requests = [e for e in events if e["type"] == "request" and e.get("role") == "milestone_verifier"]
    assert [e["review_round"] for e in requests] == list(range(1, rounds + 1))
    assert all(e["usage"]["prompt"] == 10 for e in requests)
    assert [e["response_id"] for e in requests] == [f"resp_{n+2}" for n in range(rounds)]
    approved = mode in ("direct", "inspect")
    assert bool(recorder.pending_acceptance()) is not approved
    if rounds == 3:
        assert not reviews[-1].get("tools")
        history = reviews[-1]["messages"]
        replies = [m for m in history if m["role"] == "tool"]
        assert [m["tool_call_id"] for m in replies] == ["inspect", "measure"]
        assert "error" not in replies[0]["content"], replies[0]["content"]
        assert "23" in replies[-1]["content"]
        images = [p for m in history if m["role"] == "user" and isinstance(m["content"], list) for p in m["content"]
                  if p["type"] == "image_url"]
        assert len(images) >= 2
        original = base64.b64decode(images[-1]["image_url"]["url"].split(",", 1)[1])
        assert original == robot._backend._capture.snapshot(1)["cam_head"]
        assert [e["tool"] for e in events if e["type"] == "milestone_review_tool" and e["ok"]] == [
            "show", "calculate",
        ]
        assert not any(m.get("tool_call_id") in ("inspect", "measure") for m in actor[-1]["messages"])


def test_declined_milestone_reuses_old_evidence_but_accepts_new_evidence(robot, tmp_path, monkeypatch):
    from GCWM.play import _use_workspace
    from GCWM import views

    work, run = tmp_path / "workspace", tmp_path / "run"
    seed_workspace(work)
    tools = ArmToolkit(robot, workspace=work, images="on-sim-step", feedback="pure")
    recorder = MilestoneRecorder(robot, work, run)
    tools.milestone_recorder, tools.image_context_provider = recorder, recorder.drain
    state = {"step": 1, "truncated": False, "left_tcp": [0, 0, 0]}
    cameras = views.snapshot(robot, 1)
    monkeypatch.setattr(robot, "_summary_dict", lambda: dict(state))
    monkeypatch.setattr(robot, "state", lambda: SimpleNamespace(step=1, truncated=False))
    monkeypatch.setattr(views, "snapshot", lambda *_: dict(cameras))
    check = "v.check(1, ok=True, evidence='appears stable')"
    actions = [
        "import harness\np=harness.Plan(); v=harness.Verify()\np.add_milestone('secured', target='load stable')\n" + check,
        check,  # Invalid reviewer output is retriable.
        check,
        "v.check(1, ok=True, evidence='contact edge observed')",
        check,  # Switching back to already rejected evidence is not a new review.
        "p.revise(1, target='load stable and released', reason='release also needs evidence')\n" + check,
        check,  # Physical state changes in post().
        check,  # Live image changes in post().
        check,  # New measured evidence changes in post().
        check,
    ]
    calls, reviews = [], []
    stopped = False

    def post(url, body, timeout):
        nonlocal stopped
        if body["model"] == "offline-review":
            reviews.append(body["messages"][-1]["content"])
            decision = {"verdict": "insufficient_evidence", "reason": "Contact edge occluded.",
                        "next_check": "Show the contact edge."}
            message = {"content": "unavailable" if len(reviews) == 1 else json.dumps(decision)}
        else:
            index = len(calls)
            if index == len(actions):
                stopped = True
                return 200, {"choices": [{"message": {"content": ""}}]}
            calls.append(body)
            if index == 6:
                state["left_tcp"] = [0, 0, 0.01]
            elif index == 7:
                image = io.BytesIO()
                Image.new("RGB", (640, 480), (11, 22, 33)).save(image, "PNG")
                cameras["cam_head"] = image.getvalue()
            elif index == 8:
                robot._ledger._records.append(CallRecord(
                    0, "locate", {"text_prompt": "load", "camera": "cam_head"}, 0, 0, True, False,
                    summary={"found": True, "center_xyz": [0, 0, 0.03]},
                ))
            message = {"content": "", "tool_calls": [{"id": str(index), "type": "function",
                       "function": {"name": "python", "arguments": json.dumps({"code": actions[index]})}}]}
        return 200, {"choices": [{"message": message}], "usage": {"prompt_tokens": 10, "completion_tokens": 1}}

    with _use_workspace(work):
        import harness.events
        harness.events.bind(recorder)
        stats = run_openai_agent("task", [], tools, model="offline", base_url="offline", api_key=None,
                                 max_turns=len(actions), budget_s=120, out_dir=run, transport=post,
                                 execution_reviewer_model="offline-review",
                                 should_stop=lambda: stopped,
                                 review_plan=lambda: {"task_instruction": "Secure the load."})
    assert stats["milestone_review_requests"] == len(reviews) == 7
    assert stats["input_tokens"] == 170
    plan = json.loads((work / "harness/plan.json").read_text())
    assert plan["milestones"][0]["status"] == "active"
    assert plan["milestones"][0]["acceptance"]["reused"] is True
    events = [json.loads(line) for line in (run / "openai_events.jsonl").read_text().splitlines()]
    reused = [e for e in events if e["type"] == "milestone_review_reused"]
    assert [e["call_id"] for e in reused] == ["2", "4", "9"]


def test_review_compares_to_last_kept_frame_and_preserves_endpoints():
    # A change in just one channel gives differences of 2/3, 1 and 0
    # relative to the most recently retained frame at each comparison.
    frames = [
        {"images": {"cam_head": Image.new("RGB", (640, 480), (red, 0, 0))}}
        for red in (0, 2, 3, 3, 3)
    ]
    assert _review_indices(frames) == [0, 2, 4]
    for frame in frames:
        frame["images"]["cam_left_wrist"] = frame["images"]["cam_head"]
        frame["images"]["cam_head"] = Image.new("RGB", (640, 480))
    assert _review_indices(frames) == [0, 2, 4]


@pytest.fixture
def robot(tmp_path):
    steps = Steps(tmp_path)
    images = {c: np.full((480, 640, 3), color, dtype=np.uint8)
              for c, color in zip(CAMERAS, [(255, 0, 0), (0, 255, 0), (0, 0, 255)])}
    obs = {"state": {}, "vision": {c: {"color": a} for c, a in images.items()}}
    steps.record(obs, {})
    steps.record(obs, {})
    for i in range(8):
        images["cam_head"][0, 0] = i
        steps.record_sim_frame(1, {"seq": i, "images": images}, tool="move_pose")
    def simulate(name, args):
        assert name == "wait" and args == {"steps": 10}
        return {"step": 1, "state": {}, "log": {"result": {"steps_used": 10}}}

    backend = NativeBackend(SimpleNamespace(state=steps, solved=lambda: False, _status=lambda: {},
                                            execute_tool=simulate))
    return RobodojoOfficialColourRobot(backend)


@pytest.mark.parametrize("lost_response", [False, True])
def test_batched_motion_stops_before_release_and_resumes_after_review(robot, tmp_path, monkeypatch, lost_response):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    original = robot._backend.execute_tool
    dispatched = []
    refreshed = []

    def simulate(name, args):
        if name == robot.STATE_TOOL:
            assert args == {"step": -1}
            refreshed.append(tuple(dispatched))
            return {"step": 1, "state": {}, "log": {"result": {}}}
        if name not in ("wait", "move_pose", "grip"):
            return original(name, args)
        dispatched.append(name)
        outcome = {"steps_used": args.get("steps", 1)}
        if name == "move_pose":
            if lost_response:
                raise TimeoutError("no motion acknowledgement")
            outcome.update(reached=False, blocked=True, reason="path obstructed")
        return {"step": 1, "state": {}, "log": {"result": outcome}}

    monkeypatch.setattr(robot._backend, "execute_tool", simulate)
    code = """if robo.wait(1)['steps_used'] == 1:
    try:
        move = robo.move_to([0, 0, 1])
        print(move.reached)
    finally:
        robo.set_gripper('right', robo.OPEN)"""
    finish = {"status": "success", "summary": "done"}
    turns = iter([
        [("chain", "python", {"code": code, "image_return": "none"}), ("stale", "finish", finish)],
        [("resume", "python", {"code": "if robo.wait(2)['steps_used'] == 2:\n    robo.wait(1)"})],
        [("done", "finish", finish)],
    ])
    reviews, replies = [], []

    def post(url, body, timeout):
        if "tools" in body:
            replies.append(body["messages"])
            calls = [{"id": key, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                     for key, name, args in next(turns)]
            message = {"tool_calls": calls}
        else:
            assert body["model"] == "gpt-6.2-sol"
            assert dispatched == ["wait", "move_pose"]
            reviews.append(body["messages"][-1]["content"])
            message = {"content": "Inspect the obstruction before continuing."}
        return 200, {"choices": [{"message": message}]}

    stats = run_openai_agent("test", [], tools, model="offline", base_url="offline", api_key=None,
                             out_dir=tmp_path / "run", max_turns=4, budget_s=60, transport=post,
                             execution_reviewer=True, execution_reviewer_model="gpt-6.2-sol")
    assert stats["status"] == "completed" and stats["review_requests"] == len(reviews) == 1
    assert dispatched == ["wait", "move_pose", "wait", "wait", "wait"]
    assert refreshed == ([("wait", "move_pose")] if lost_response else [])
    feedback = {m["tool_call_id"]: json.loads(m["content"]) for m in replies[1] if m["role"] == "tool"}
    pause = feedback["chain"]["motion_pause"]
    assert pause["action"] == "move_pose"
    assert pause["reason"] == ("TimeoutError: no motion acknowledgement" if lost_response else "path obstructed")
    assert feedback["stale"]["skipped_after"] == "chain"
    assert "execution_review" in feedback["chain"]
    assert json.loads(reviews[0][0]["text"])["stopped_action"] == pause
    assert any(part["type"] == "image_url" for part in reviews[0]) == (not lost_response)


@pytest.mark.parametrize(("opening_images", "independent_failure"), [("none", False), ("final", False), ("final", True)])
def test_missing_grasp_evidence_reviews_only_observed_failure(robot, tmp_path, monkeypatch, opening_images, independent_failure):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    capture = robot._backend._capture
    dispatched = []
    if independent_failure:
        checkpoint = dict(source=dict(native_step=1, cameras=["cam_head"]),
                          milestone=dict(name="other physical outcome", status="failed"))
        def checkpoints():
            if (robot._ledger.motion_pause or {}).get("kind") == "grasp_evidence_required":
                return [("other.png", capture.snapshot(1)["cam_head"], "cam_head", checkpoint)]
            return []
        tools.image_context_provider = checkpoints

    def simulate(name, args):
        if name != "view_env_state":
            dispatched.append((name, args.get("gripper", args.get("steps"))))
        return {"step": 1, "state": {}, "log": {"result": {"steps_used": int(name != "view_env_state")}}}

    monkeypatch.setattr(robot._backend, "execute_tool", simulate)
    denied = "try:\n    robo.set_gripper('right', robo.CLOSE)\nfinally:\n    robo.wait(1)"
    verify = ("robo.grasp_check('right', step=1, camera='cam_right_wrist', "
              "pads=('near face under pad', 'far face inside opposite pad'), depth='both overlap the middle', aligned=True); "
              "g = robo.set_gripper('right', robo.CLOSE)")
    turns = iter([
        ("open", "python", dict(code="g = robo.set_gripper('right', robo.OPEN, gap_mm=75)", image_return=opening_images)),
        ("denied", "python", dict(code=denied, image_return="none")),
        ("checked", "python", dict(code=verify, image_return="none")),
        ("done", "finish", dict(status="success", summary="done")),
    ])
    replies = []

    def post(url, body, timeout):
        if "tools" not in body:
            assert independent_failure
            content = body["messages"][-1]["content"]
            assert "stopped_action" not in json.loads(content[0]["text"])
            assert any(part["type"] == "image_url" for part in content)
            return 200, {"choices": [{"message": {"content": json.dumps(dict(advice="Inspect the other outcome.", failure=None))}}]}
        replies.append(deepcopy(body["messages"]))
        key, tool, args = next(turns)
        if key == "checked":
            # The current API request has not yet succeeded. Delivery grants no access early.
            assert ("cam_right_wrist" in capture.delivered_endpoint_cameras(1)) == (opening_images == "final")
        call = {"id": key, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}
        return 200, {"choices": [{"message": {"tool_calls": [call]}}]}

    stats = run_openai_agent("test", [], tools, model="offline", base_url="offline", api_key=None,
                             out_dir=tmp_path / "run", max_turns=5, budget_s=60, transport=post,
                             execution_reviewer=True, execution_reviewer_model="reviewer")
    assert stats["status"] == "completed" and stats["review_requests"] == int(independent_failure)
    assert dispatched == [("grip", -1), ("grip", 1), ("wait", 10)]  # Final settle only.
    feedback = next(json.loads(m["content"]) for m in replies[2] if m.get("tool_call_id") == "denied")
    pause = feedback["motion_pause"]
    assert (pause["kind"], pause["arm"], pause["step"]) == ("grasp_evidence_required", "right", 1)
    assert pause["issue"] == "visual_evidence"
    assert "grasp_check" in pause["reason"] and "exception" not in feedback
    after_denial = replies[2][next(i for i, m in enumerate(replies[2]) if m.get("tool_call_id") == "denied") + 1:]
    assert sum(m["role"] == "user" for m in after_denial) == int(opening_images == "none" or independent_failure)
    assert capture.delivered_endpoint_cameras(1) == set(CAMERAS)
    assert not capture.delivered_endpoint_cameras(0)


def test_grasp_change_interrupts_later_motion(robot, tmp_path, monkeypatch):
    tools = ArmToolkit(robot, workspace=tmp_path, images="on-sim-step", feedback="pure")
    capture = robot._backend._capture
    sent = []

    def simulate(name, args):
        sent.append(name)
        opening = 0.20 if name == "grip" else 0.08
        state = {"left_ee_joint_state": [opening]}
        pixels = np.zeros((12, 16, 3), dtype=np.uint8)
        capture.record({"state": state, "vision": {c: {"color": pixels} for c in CAMERAS}}, {})
        return {"step": len(capture.records) - 1, "state": {"state": state},
                "log": {"result": {"steps_used": 1, "opening": opening}}}

    monkeypatch.setattr(robot._backend, "execute_tool", simulate)
    result = tools.execute_tool("python", {"code": "robo.set_gripper('left', robo.CLOSE)\n"
                                             "robo.wait(1)\nrobo.set_gripper('left', robo.OPEN)"})
    assert sent == ["grip", "wait"]
    assert "opening narrowed" in result.result["motion_pause"]["reason"]
    assert result.review_images[3].startswith("grasp_")
    resumed = tools.execute_tool("python", {"code": "robo.wait(1)\nrobo.wait(1)"})
    assert "motion_pause" not in resumed.result and sent == ["grip", "wait", "wait", "wait"]


def test_caught_invalid_motion_still_stops_the_cell(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    result = tools.execute_tool("python", {"code": "try:\n    robo.wait(0)\nexcept ValueError:\n"
                                             "    robo.set_gripper('left', robo.OPEN)"})
    assert result.result["motion_pause"]["action"] == "wait"
    assert not [r for r in robot._ledger.records if r.stateful]


def test_lite_can_reopen_a_delivered_view_after_stage_archival(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    tr = _Transcript(tmp_path, history_milestones_only=True)
    tr.add({"role": "user", "content": "task"})
    for n in range(36):
        tr.add({"role": "assistant", "content": "inspect"})
        if n == 0:
            result = tools.execute_tool("python", {"code": "robo.wait(10)\nrobo.show('cam_head')"})
            assert result.ok
            batch = list(zip(result.result["images"], result.images, strict=True))
            tr.add({"role": "user"}, batch, image_cameras=result.image_cameras,
                   on_sent=result.on_sent)
            tr.publish()
            first = result.images[-1]
        elif n in (34, 35):
            tr.add({"role": "user"}, [(f"overlay_{n}.png", b"overlay")])
    tr.trim_lite_history(60000, toolkit=tools)
    assert not any("step_0001_" in p.recorded["image_ref"] for p in tr._image_parts)
    original = tools.execute_tool("python", {"code": "robo.show('cam_head', step=1)"})
    assert original.ok and original.images[-1] == first


def test_show_with_motion_delivers_original_once_without_early_access(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    result = tools.execute_tool("python", {"code": """
robo.wait(10)
robo.show('cam_head')
robo.show('cam_head', step=1)
robo.show('cam_left_wrist')
try:
    robo.image()
except ValueError:
    print("pending")
"""})
    assert result.ok and result.result["stdout"].strip() == "pending"
    assert result.result["images"] == [
        "step_0001_sim_008_overview.jpg", "original_step_0001_sim_008_cam_head.png",
        "original_step_0001_sim_008_cam_left_wrist.png"]
    assert result.image_cameras == [None, "cam_head", "cam_left_wrist"]
    capture = robot._backend._capture
    assert result.images[1] == capture.candidates(1, last_only=True)[0]["images"]["cam_head"]
    assert not capture.delivered_endpoint_cameras(1)
    transcript = _Transcript(tmp_path, history_milestones_only=True)
    transcript.add({"role": "user"}, list(zip(result.result["images"], result.images)),
                   image_cameras=result.image_cameras, on_sent=result.on_sent)
    transcript.enforce_image_limit(1)
    transcript.publish()
    assert capture.delivered_endpoint_cameras(1) == {"cam_left_wrist"}
    assert robot.image("cam_left_wrist").shape == (480, 640, 3)
    with pytest.raises(ValueError, match="unavailable"):
        robot.show("cam_head")


def test_later_action_replaces_pending_endpoint_view(robot, tmp_path, monkeypatch):
    capture = robot._backend._capture
    images = {c: np.zeros((480, 640, 3), dtype=np.uint8) for c in CAMERAS}
    capture.record({"state": {}, "vision": {k: {"color": a} for k, a in images.items()}}, {})
    capture.record_sim_frame(2, {"seq": 0, "images": images}, tool="wait")
    steps = iter([1, 2])

    def simulate(name, args):
        assert name == "wait"
        return {"step": next(steps), "state": {}, "log": {"result": {"steps_used": 1}}}

    monkeypatch.setattr(robot._backend, "execute_tool", simulate)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    result = tools.execute_tool("python", {"code": """
robo.wait(1)
robo.show("cam_head")
robo.wait(1)
robo.show("cam_right_wrist")
"""})
    assert result.ok
    assert result.result["images"] == [
        "step_0002_sim_001_overview.jpg", "original_step_0002_sim_001_cam_right_wrist.png"]
    assert not capture.delivered_endpoint_cameras(1)


def test_show_after_motion_never_requests_an_unseen_intermediate_frame(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    result = tools.execute_tool("python", {"code": "robo.wait(10); robo.show(sim_step=1)"})
    assert not result.ok and "unavailable" in result.result["exception"]
    assert not any(name.startswith("original_") for name in result.result["images"])
    result = tools.execute_tool("python", {"code": "robo.wait(10); robo.show()", "image_return": "none"})
    assert not result.images and "cam_head" in result.result["image_warnings"][0]
    assert not robot._backend._capture.delivered_endpoint_cameras(1)
    assert not tools.execute_tool("python", {"code": "robo.show()"}).ok


def test_lookup_and_failure_review(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path, images="on-sim-step")
    record = SimpleNamespace(stateful=True, tool="move_pose", summary={"step": 1, "reached": False})
    result = tools._attach_images({}, True, {}, [record])
    assert result.result["images"] == [
        "step_0001_sim_008_overview.jpg", "step_0001_error_review.jpg",
    ]
    assert result.review_images == {1: "step_0001_error_review.jpg"}
    assert result.image_cameras == [None, None]
    overview, review = result.images
    sheet = Image.open(io.BytesIO(overview))
    assert sheet.size == (960, 528)
    for point, channel in [((320, 200), 0), ((800, 100), 1), ((800, 400), 2)]:
        assert sheet.getpixel(point)[channel] >= 250
    # These eight frames differ by just one pixel. Only the endpoints survive.
    review_image = Image.open(io.BytesIO(review))
    assert review_image.size == (960, 288)
    for offset in (0, 480):
        for x, y, channel in [(160, 120, 0), (400, 80, 1), (400, 220, 2)]:
            assert review_image.getpixel((offset + x, y))[channel] >= 250
    # Human debugging retains the full archive, even before the first request.
    folder = tmp_path / "steps" / "0001"
    assert len(list(folder.glob("sim_*/*.png"))) == 8 * len(CAMERAS)
    assert robot.sim_frames(1) == []
    with pytest.raises(ValueError, match="unavailable"):
        robot.show("cam_head", step=1, sim_step=1)
    transcript = _Transcript(tmp_path)
    transcript.add({"role": "user"}, list(zip(result.result["images"], result.images)),
                   on_sent=result.on_sent)
    transcript.publish()
    frames = robot.sim_frames(1)
    assert [f["sim_step"] for f in frames] == [1, 8]
    assert set(frames[0]["images"]) == set(CAMERAS)
    assert set(frames[1]["images"]) == set(CAMERAS)
    assert robot.image("cam_head", step=1)[0, 0].tolist() == [7, 7, 7]
    assert (folder / "sim_004/cam_head.png").is_file()
    assert (folder / "sim_001/cam_left_wrist.png").is_file()
    assert len(json.loads((folder / "frames.json").read_text())) == 8
    robot.show("cam_head", step=1, sim_step=1)
    assert len(robot._take_show_requests()) == 1
    robot.show("cam_left_wrist", step=1, sim_step=1)
    with pytest.raises(ValueError, match="unavailable"):
        robot.show("cam_head", step=1, sim_step=4)
    with pytest.raises(IndexError, match="unavailable"):
        robot.sim_frames(1, sim_step=4)
    with pytest.raises(ValueError, match="unavailable"):
        robot.artifact("../sim_004/cam_head.png", step=1)
    with pytest.raises(ValueError, match="unavailable"):
        robot.show(step=1, sim_step=99)


@pytest.mark.parametrize("crop_key", ["bbox", "box", "roi"])
def test_inspection_groups_only_delivered_views_with_native_pixel_marks(robot, tmp_path, crop_key):
    robot._lite_mode = crop_key == "roi"
    capture = robot._backend._capture
    capture.on_delivery([{"step": 0, "images": {"cam_head": None}},
                         {"step": 1, "sim_step": 2, "images": {"cam_left_wrist": None}}])()
    tools = ArmToolkit(robot, workspace=tmp_path / "inspect", images="on-sim-step", feedback="pure")
    panels = [{"camera": "cam_head", "step": 0, crop_key: [10, 20, 90, 80], "marks": [49.5, 49.5]},
              {"camera": "cam_left_wrist", "sim_step": 2},
              {"camera": "cam_right_wrist", "sim_step": 2}]
    result = tools.execute_tool("python", {"code": f"robo.inspect_views({panels!r})"})
    assert result.ok and "cam_right_wrist" in result.result["value"] and "'shown': 2" in result.result["value"]
    assert "motion" not in result.result and len(result.images) == 1
    sheet = Image.open(io.BytesIO(result.images[0]))
    assert sheet.format == "JPEG" and sheet.size == (960, 408)
    assert sheet.getpixel((90, 90))[0] > 245 and sheet.getpixel((700, 150))[1] > 245
    red, green, blue = sheet.getpixel((240, 228))
    assert red < 50 and min(green, blue) > 200
    assert robot.image("cam_head", step=0)[50, 50].tolist() == [255, 0, 0]
    denied = robot.inspect_views([{"camera": "cam_right_wrist", "sim_step": 2}])
    assert denied["shown"] == 0 and not robot._take_show_requests()
    with pytest.raises(ValueError, match="Recent delivered endpoint steps for cam_head: 0"):
        robot.image("cam_head", step=1)
    with pytest.raises(ValueError, match="one crop"):
        robot.inspect_views([{"camera": "cam_head", "box": [0, 0, 10, 10], "bbox": [5, 5, 15, 15]}])
    if crop_key == "roi":
        with pytest.raises(ValueError, match="one crop"):
            robot.inspect_views([dict(panels[0], bbox=[0, 0, 10, 10])])


def test_milestone_and_identical_action_share_one_delivered_overview(robot, tmp_path):
    capture = robot._backend._capture
    # Make the final snapshot match the last simulator frame exactly.
    last = capture.candidates(1, last_only=True)[0]
    for camera, data in last["images"].items():
        capture.artifact_path(camera + ".png", 1).write_bytes(data)
    recorder = MilestoneRecorder(
        SimpleNamespace(state=lambda: SimpleNamespace(step=1), _backend=robot._backend),
        tmp_path, tmp_path / "result",
    )
    plan = {"milestones": [{"name": "hold", "status": "completed"},
                           {"name": "place", "status": "pending"}]}
    recorder("verify.check", {"record": {"milestone": "hold", "ok": True, "evidence": "lifted"},
                              "plan": plan})
    recorder("plan.mark", {"name": "hold", "status": "completed", "plan": plan})
    tools = ArmToolkit(robot, workspace=tmp_path, images="on-sim-step")
    tools.image_context_provider = recorder.drain
    record = SimpleNamespace(stateful=True, tool="move_pose", summary={"step": 1})
    tools._python = lambda code: tools._attach_images({}, True, {}, [record])
    result = tools.execute_tool("python", {"code": "pass"})
    transcript = _Transcript(tmp_path, history_milestones_only=True, history_image_cameras=["cam_head"])
    transcript.add({"role": "user"}, list(zip(result.result["images"], result.images)),
                   image_contexts=result.image_contexts, image_cameras=result.image_cameras,
                   on_sent=result.on_sent)
    caption, picture = transcript.messages[0]["content"]
    assert transcript._image_parts[0].context["plan_remaining"] == 1
    assert transcript._image_parts[0].context["plan_total"] == 2
    assert "lifted" in caption["text"] and "sim frame 8" in caption["text"]
    assert caption["text"].startswith("Milestone 1 | hold | completed\nstep 1 | sim frame 8")
    assert picture["image_url"]["url"].startswith("data:image/jpeg;base64,")
    with pytest.raises(ValueError, match="unavailable"):
        robot.show("cam_right_wrist", step=1)
    # A default lookup immediately after motion points to the new, unsent step.
    with pytest.raises(ValueError, match="unavailable at step=1"):
        robot.image("cam_right_wrist")
    transcript.publish()
    assert robot.image("cam_right_wrist").shape == (480, 640, 3)
    original = robot.image("cam_head").copy()
    overlay = robot.check_projection([-.18, 0, .8], observed=[195, 240], overlay=True)
    assert overlay["in_frame"] and not np.array_equal(overlay["image"], original)
    np.testing.assert_array_equal(robot.image("cam_head"), original)
    for camera in CAMERAS:
        robot.show(camera, step=1)
        robot.show(camera, step=1, sim_step=8)
    transcript.add({"role": "user"}, [("display_0.png", b"next")], caption_views=True)
    assert transcript.messages[0]["content"] == [caption, picture]


def test_compact_prompt_keeps_signatures_and_supports_live_doc_lookup(robot, tmp_path):
    full = api_reference(type(robot))
    compact = api_reference(type(robot), compact=True)
    prompt = build_prompt(SimpleNamespace(render=lambda: "Offline task"),
                          images="on-sim-step", feedback="pure")
    assert len(compact) < len(full) / 2
    assert "# API reference" not in prompt and "# Operating knowledge" not in prompt
    assert "## Additional robot methods" not in prompt
    # Group the live API by use without dropping or duplicating signatures.
    lines = prompt.splitlines()
    for line in compact.splitlines():
        if line.strip().startswith(("robo.", "class ")):
            assert lines.count(line.strip()) == 1, line
    groups = {
        "## Observation API": ("state", "show", "inspect_views"),
        "## Fixed camera intrinsics": ("intrinsics", "camera_meta"),
        "## Measuring a scene": ("triangulate", "locate", "approach_gap"),
        "## Demo API": ("demo",),
        "## Motion calls": ("move_to", "move_both", "set_gripper"),
        "## Contact views": ("contact_view", "contact_check"),
        "## Path checks": ("protect", "payload", "preview_focus", "preview_history", "preview_both", "preview_routes"),
        "### Grasp": ("grasp_check",),
        "### Hold": ("hold",),
        "### Transfer": ("transfer",),
        "### Insert": ("held_tip", "insert"),
        "### Home": ("home",),
    }
    for heading, methods in groups.items():
        body = prompt.split(heading + "\n", 1)[1]
        body = body.split("\n### " if heading.startswith("### ") else "\n## ", 1)[0].split("\n# ", 1)[0]
        for method in methods:
            signature = next(line for line in compact.splitlines()
                             if line.startswith((f"robo.{method}(", f"robo.{method} ->")))
            assert signature in body.splitlines()
    from GCWM.gripper import MAX_GAP_MM
    assert f"{MAX_GAP_MM:g} mm between pads ({MAX_GAP_MM / 2:g} mm travel per finger)" in prompt
    results = prompt.split("# Class definitions and exceptions\n", 1)[1]
    assert "Python attributes" in results and "check `reason` when available" in results
    assert "class Move(" in results and "EpisodeFinished" in results and "robo." not in results
    skills, primitives = compact.split("Motion, sensing and state:")
    for name in ("transfer", "insert", "home"):
        assert f"robo.{name}(" in skills and f"robo.{name}(" not in primitives
    assert "robo.handoff(" not in compact and "robo.preview_home(" not in compact
    assert "robo.move_to(" in primitives
    assert "robo.move_both(left, right, *, contact=None, milestones=None) -> DualMove" in compact
    assert "check_result" not in prompt
    assert "robo.wait(" in compact and "speed=" in compact
    assert "*, step=-1, sim_step=None" in compact
    assert "robo.intrinsics ->" in compact and "robo.KEEP = 0" in compact
    assert "robo.world_map(" not in compact and "robo.backend" not in compact
    for cls in robot.RESULT_TYPES:
        line = next(s for s in compact.splitlines() if s.startswith(f"class {cls.__name__}("))
        assert line == f"class {cls.__name__}(" + ", ".join(f.name for f in fields(cls)) + ")"

    # Exercise the actual Python tool, including the import guard and output path.
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    detail = inspect.getdoc(robot.move_to)
    assert detail.splitlines()[-1] in full and detail.splitlines()[-1] not in prompt
    lookup = tools.execute_tool("python", {
        "code": "import inspect\nprint(inspect.getdoc(robo.move_to))"
    })
    assert lookup.result["stdout"].strip() == detail
    assert not tools.turns[-1]["moved"] and not tools.turns[-1]["sandbox_flags"]
    assert "terminated=true" not in str(tools.get_tools_spec())


def test_python_call_limit_allows_long_runs_and_stops_at_configured_boundary(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", max_turns=300)
    for used in (100, 299):
        tools._cell_index = used
        result = tools.execute_tool("python", {"code": "x = 42"})
        assert result.result["cell"] == used + 1
        assert not tools.turn_budget_exhausted
    refused = tools.execute_tool("python", {"code": "x = 43"})
    assert "call budget exhausted" in refused.result["error"]
    assert tools.turn_budget_exhausted
    assert not (tmp_path / "work" / "cell_301.py").exists()


def test_real_request_layout_and_explicit_lookup(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    card = SimpleNamespace(max_env_steps=100, render=lambda: "Offline task")
    prompt, task = build_prompt_parts(card, budget_s=60, images="on-sim-step")
    assert "astra" not in prompt.lower()
    flat = " ".join(prompt.split())
    assert "Pair independent moves in `robo.move_both`" in flat
    assert "Keep clear whichever hand finishes first" in flat
    assert "Once its overview arrives, read the original in a later call" in flat
    assert "move the hands out of the handoff area one at a time" not in flat
    for removed in ("max_context_images", "human debugging", "policy self-checks",
                    "np.linalg.lstsq", "Scene facts / unresolved questions", "Boundary of this call",
                    "Plan follows planning principles", "Action follows motion rules", "Module 2"):
        assert removed not in prompt
    for camera, meta in robot.intrinsics.items():
        assert f"{camera}  shape={meta['shape']}  K={meta['intrinsic_matrix']}" in prompt
    initial = [tmp_path / "steps/0000" / (c + ".png") for c in CAMERAS]
    calls = [("python", {"code": "robo.show('cam_right_wrist', step=0)", "image_return": "none"}),
             ("finish", {"status": "success", "summary": "offline check"})]
    seen = []

    def post(url, body, timeout_s):
        # Both the opening overview and calibration stay in the prefix.
        opening = body["messages"][0]
        assert all(m["role"] != "system" for m in body["messages"])
        assert task not in prompt
        assert opening["role"] == "user"
        assert opening["content"][0] == {"type": "text", "text": prompt + "\n\n" + task}
        assert sum(str(m.get("content")).count("# Fixed camera intrinsics")
                   for m in body["messages"]) == 1
        seen.append([part["image_url"]["url"] for msg in body["messages"]
                     if isinstance(msg.get("content"), list) for part in msg["content"]
                     if part["type"] == "image_url"])
        name, args = calls.pop(0)
        call = {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return 200, {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [call]}}]}

    run_openai_agent(task, initial, tools, system_prompt=prompt, model="offline", base_url="http://localhost/v1",
                     api_key=None, max_turns=3, budget_s=10, out_dir=tmp_path / "run",
                     transport=post, nudges=0, initial_image_cameras=list(CAMERAS),
                     history_image_cameras=["cam_head"], history_milestones_only=True)
    assert list(map(len, seen)) == [1, 2]
    assert seen[0][0].startswith("data:image/jpeg;base64,")
    assert seen[1][0] == seen[0][0]
    assert seen[1][1].startswith("data:image/png;base64,")
    assert base64.b64decode(seen[1][1].split(",")[1]) == initial[2].read_bytes()
    robot.show("cam_left_wrist", step=0)


def test_rejected_request_does_not_expose_opening(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    initial = [tmp_path / "steps/0000" / (c + ".png") for c in CAMERAS]
    run = tmp_path / "run"
    result = run_openai_agent(
        "test", initial, tools, model="offline", base_url="http://localhost/v1",
        api_key=None, max_turns=1, budget_s=10, out_dir=run,
        transport=lambda *_: (400, "rejected"), initial_image_cameras=list(CAMERAS),
    )
    assert result["errors"]
    assert initial[0].is_file()
    with pytest.raises(ValueError, match="unavailable"):
        robot.show("cam_head", step=0)


def test_request_limit_grants_only_the_delivered_review(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    checkpoint = {"checkpoint_id": "check_1", "source": {"native_step": 1},
                  "milestone": {"name": "grasp", "status": "failed"}}
    pending = [("check.png", robot._backend._capture.snapshot(1)["cam_head"], "cam_head", checkpoint)]
    tools.image_context_provider = lambda: [pending.pop()] if pending else []
    calls = [("python", {"code": "pass"}),
             ("python", {"code": "robo.show('cam_head', step=1, sim_step=1)"}),
             ("finish", {"status": "success", "summary": "offline check"})]
    images = []

    def post(url, body, timeout_s):
        images.append([part["image_url"]["url"] for msg in body["messages"]
                       if isinstance(msg.get("content"), list) for part in msg["content"]
                       if part["type"] == "image_url"])
        name, args = calls.pop(0)
        call = {"id": str(len(images)), "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}
        return 200, {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [call]}}]}

    run_openai_agent("test", [], tools, model="offline", base_url="http://localhost/v1",
                     api_key=None, max_turns=4, budget_s=10, out_dir=tmp_path / "run",
                     transport=post, nudges=0, max_context_images=1)
    assert list(map(len, images)) == [0, 1, 1]
    assert images[1][0].startswith("data:image/jpeg;base64,")
    assert images[2][0].startswith("data:image/png;base64,")
    assert [f["sim_step"] for f in robot.sim_frames(1)] == [1, 8]
    robot.show("cam_right_wrist", step=1, sim_step=8)


def test_failed_verification_reviews_once_without_motion(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    checkpoint = {"checkpoint_id": "check_1", "source": {"native_step": 1},
                  "milestone": {"name": "grasp", "status": "failed"}}
    tools.image_context_provider = lambda: [
        ("check.png", robot._backend._capture.snapshot(1)["cam_head"], "cam_head", checkpoint)
    ]
    first = tools.execute_tool("python", {"code": "pass"})
    assert first.result["images"] == ["check.png", "step_0001_error_review.jpg"]
    assert first.review_images == {1: "step_0001_error_review.jpg"}
    assert first.image_contexts == [checkpoint, None]
    transcript = _Transcript(tmp_path)
    transcript.add({"role": "user"}, list(zip(first.result["images"], first.images)),
                   image_contexts=first.image_contexts, image_cameras=first.image_cameras,
                   on_sent=first.on_sent)
    # The budget drops the milestone before transmission. Only the review survives.
    transcript.enforce_image_limit(1)
    transcript.publish()
    assert len(list((tmp_path / "images").iterdir())) == 2
    # The dropped checkpoint cannot grant access to a distinct final snapshot.
    assert robot.image("cam_head", step=1)[0, 0].tolist() == [7, 7, 7]
    assert robot.image("cam_right_wrist", step=1)[0, 0].tolist() == [0, 0, 255]
    assert [f["sim_step"] for f in robot.sim_frames(1)] == [1, 8]
    again = tools.execute_tool("python", {"code": "pass"})
    assert again.result["images"] == ["check.png"]


def _motion(robot, name, kwargs, samples, **summary):
    capture = robot._backend._capture
    state = dict(capture.records[-1]["state"])
    step = len(capture.records)
    for index, opening in enumerate(samples):
        state["left_ee_joint_state"] = [opening]
        images = {camera: np.full((12, 16, 3), index * 8, dtype=np.uint8) for camera in CAMERAS}
        capture.record_sim_frame(step, dict(seq=index, images=images, gripper_state=state), tool=name)
    capture.record({"state": state}, {})
    record = robot._ledger.open(name, kwargs, stateful=True)
    record.summary.update(step=step, steps_used=len(samples), **summary)
    return record


def test_successful_lift_with_slip_reviews_the_grasp_before_retry(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    close = _motion(robot, "grip", dict(arm="left", gripper=1), [.9, .6, .3, .12, .027])
    ordinary = tools._attach_images({}, True, {}, [close])
    assert len(ordinary.images) == 1 and ordinary.review_images == {}
    lift = _motion(robot, "move_pose", dict(arm="left", gripper=1, xyz=[0, 0, 1]),
                   [.027, .026, .025, 0, 0, 0, 0], reached=True)
    result = tools._attach_images({}, True, {}, [lift])
    assert result.result["images"][-1] == "grasp_0002_0003_review.jpg"
    assert result.review_images == {3: "grasp_0002_0003_review.jpg"}
    assert len(result.images) == 2
    assert Image.open(io.BytesIO(result.images[-1])).size == (960, 864)
    transcript = _Transcript(tmp_path)
    transcript.add({"role": "user"}, list(zip(result.result["images"], result.images)),
                   image_contexts=result.image_contexts, on_sent=result.on_sent, caption_views=True)
    parts = transcript.messages[-1]["content"]
    assert parts[-1]["type"] == "image_url"
    caption = parts[-2]["text"]
    assert "step 2 0.027 -> step 3 0.000" in caption and "target reached" in caption
    assert "likely cause" not in caption  # Guidance lives in the prompt; captions carry observations.
    assert robot.sim_frames(2) == []
    transcript.publish()
    assert [f["sim_step"] for f in robot.sim_frames(2)] == [1, 5]
    assert [f["sim_step"] for f in robot.sim_frames(3)] == [1, 3, 4, 7]
    assert all(set(f["images"]) == set(CAMERAS) for f in robot.sim_frames(3))
    blocked = _motion(robot, "move_pose", dict(arm="left", gripper=1), [], reached=False)
    assert not tools._attach_images({}, True, {}, [blocked]).images
    assert tools._error_review(4, {}, {}) is None


@pytest.mark.parametrize("mode", ["advice", "timeout", "empty", "disabled"])
def test_expert_diagnoses_once_and_actor_can_inspect_original(robot, tmp_path, monkeypatch, mode):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    history = [{"target": "load", "purpose": "lift", "failed": 2}]
    monkeypatch.setattr(robot._ledger, "review_previews", lambda plan: history if plan.get("milestone_id") == 1 else [])
    execute = tools.execute_tool
    slip = {}

    def action(name, args):
        if name == "python" and args["code"] == "lift":
            _motion(robot, "grip", dict(arm="left", gripper=1), [.6, .2, .027])
            lift = _motion(robot, "move_pose", dict(arm="left", xyz=[0, 0, 1]),
                           [.027, .026, 0, 0], reached=True)
            result = tools._attach_images({}, True, {}, [lift])
            slip["label"] = result.review_images[3]
            return result
        result = execute(name, args)
        if name == "python" and result.images:
            # A later verification can return an overview of the same failed step.
            # Include a fresh, real montage alongside the requested original.
            montage = robot._backend._capture.candidates(3, last_only=True)[0]
            from GCWM.views import overview
            result.images.append(overview(montage["images"], step=3))
            result.image_cameras.append(None)
            result.result["images"].append("recheck.jpg")
            result.review_images[3] = "recheck.jpg"
        return result

    monkeypatch.setattr(tools, "execute_tool", action)
    actions = iter([("python", {"code": "lift"}),
                    ("python", {"code": "robo.show('cam_left_wrist', step=3, sim_step=1)"}),
                    ("finish", {"status": "success", "summary": "checked"})])
    actor, reviewer = [], []
    intent = "Lift straight and keep the wrist angle fixed."
    advice = "The fingers close further on the lift. Check whether the edge slips before changing contact."

    def post(url, body, timeout_s):
        if "tools" not in body:
            reviewer.append((body, timeout_s, robot.sim_frames(3)))
            if mode == "timeout":
                raise TimeoutError("offline")
            return 200, {"choices": [{"message": {"content": advice if mode == "advice" else ""}}],
                         "usage": {"prompt_tokens": 12, "completion_tokens": 7,
                                   "prompt_tokens_details": {"cached_tokens": 2}}}
        assert body["model"] == "offline"
        actor.append(json.loads(json.dumps(body["messages"])))
        name, args = next(actions)
        call = {"id": str(len(actor)), "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}
        return 200, {"choices": [{"message": {"content": intent, "tool_calls": [call]}}],
                     "usage": {"prompt_tokens": 20, "completion_tokens": 3}}

    run = tmp_path / "run"
    reviewer_model = "offline-review" if mode in ("advice", "disabled") else None
    stats = run_openai_agent("ACTOR_PRIVATE_HISTORY", [], tools, model="offline", base_url="offline",
                             api_key=None, max_turns=4, budget_s=120, out_dir=run, transport=post,
                             execution_reviewer_model=reviewer_model, execution_reviewer_max_tokens=4096,
                             execution_reviewer_reasoning_effort="high" if mode == "advice" else None,
                             execution_reviewer=mode != "disabled", extra_body={"reasoning_effort": "medium"},
                             review_plan=lambda: {"goal": "lift the load", "milestone_id": 1, "milestone_hint": "pickup",
                                                  "milestone_target": "clear the support"})
    assert len(actor) == 3 and stats["errors"] == [] and stats["status"] == "completed"
    assert len(reviewer) == stats["review_requests"] == (mode != "disabled")
    assert stats["requests"] == len(actor) + len(reviewer)
    assert stats["models"] == (["offline", "offline-review"] if mode == "advice" else ["offline"])
    assert stats["input_tokens"] == (72 if mode in ("advice", "empty") else 60)
    assert stats["output_tokens"] == (16 if mode in ("advice", "empty") else 9)
    assert stats["cached_input_tokens"] == (2 if mode in ("advice", "empty") else 0)
    feedback = json.loads(next(m["content"] for m in actor[1] if m["role"] == "tool"))
    if mode == "advice":
        assert feedback["execution_review"] == {"step": 3, "advice": advice}
    else:
        assert "execution_review" not in feedback
        assert "Measured opening" in str(actor[1][-1]["content"])
    assert any(p.get("image_url", {}).get("url", "").startswith("data:image/png")
               for p in actor[2][-1]["content"])
    if reviewer:
        body, timeout, visible = reviewer[0]
        assert visible == [] and 30 < timeout <= 60 and body["model"] == (reviewer_model or "offline")
        assert body["reasoning_effort"] == ("high" if mode == "advice" else "medium")
        assert body["max_tokens"] == 4096
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        context, image = body["messages"][1]["content"]
        evidence = json.loads(context["text"])
        assert evidence["actor_intent"] == intent and evidence["milestone_target"] == "clear the support"
        assert evidence["preview_history"] == history
        assert [a["action"] for a in evidence["recent_actions"]] == ["grip", "move_pose"]
        assert "0.027" in evidence["motion_evidence"] and "ACTOR_PRIVATE_HISTORY" not in str(body)
        assert image == actor[1][-1]["content"][-1]
        events = [json.loads(line) for line in (run / "openai_events.jsonl").read_text().splitlines()]
        logged = [e for e in events if e.get("role") == "execution_reviewer"]
        assert len(logged) == 1 and logged[0]["image"] == slip["label"]
        assert logged[0]["model"] == body["model"]
        assert logged[0]["reasoning_effort"] == body["reasoning_effort"]
        assert logged[0]["ok"] == (mode == "advice")
        if mode == "empty":
            assert logged[0]["choice_count"] == 1 and logged[0]["content_chars"] == 0
            assert logged[0]["has_tool_calls"] is False


@pytest.mark.parametrize(("entry", "outcome"), [
    ("give_up", "approved"), ("finish:stuck", "denied"), ("finish:failure", "approved"),
    ("give_up", "malformed"), ("give_up", "timeout"), ("give_up", "blocked_home"),
    ("give_up", "truncated_home"), ("give_up", "no_image"), ("give_up", "episode_over"),
    ("finish:stuck", "mixed"), ("give_up", "mixed"),
])
def test_give_up_requires_independent_approval_and_measured_home(robot, tmp_path, monkeypatch, entry, outcome):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    reason = "The load is out of reach after the alternative approach."
    task = "Move the load to the support."
    avoid = [[[.1, .2, .3], [.2, .3, .4]]]
    state = {"step": 1, "truncated": False, "left_gripper": .6}
    plan = {"milestone_id": 1, "milestones": [{"id": 1, "name": "support", "status": "active"}]}
    monkeypatch.setattr(robot, "_summary_dict", lambda: state)
    monkeypatch.setattr(robot, "_last_state", SimpleNamespace(task=task))
    if outcome == "no_image":
        monkeypatch.setattr(robot._backend._capture, "snapshot", lambda step: {})
    sequence, reviews, actor_feedback = [], [], []
    external_stop = False

    def home(*, arm, avoid):
        sequence.append(("home", arm, avoid))
        return SimpleNamespace(reached=outcome != "blocked_home", blocked=outcome == "blocked_home",
                               truncated=outcome == "truncated_home", reason=None, steps_used=5)

    monkeypatch.setattr(robot, "home", home)

    def post(url, body, timeout):
        nonlocal external_stop
        if "tools" not in body:
            sequence.append("review")
            reviews.append((body, timeout))
            if outcome == "timeout":
                raise TimeoutError
            if outcome == "episode_over":
                external_stop = True
            verdict = {"approved": outcome != "denied", "reason": "Inspect the far edge."}
            if outcome == "malformed":
                verdict["approved"] = "true"
            return 200, {"choices": [{"message": {"content": json.dumps(verdict)}}],
                         "usage": {"prompt_tokens": 11, "completion_tokens": 5}}
        if sequence:
            actor_feedback.extend(json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool")
            external_stop = True  # The environment ends our test after the actor receives the decision.
            return 200, {"choices": [{"message": {"content": "Inspect the scene again."}}]}
        sequence.append("actor")
        name, _, status = entry.partition(":")
        payload = {"summary": reason, "status": status} if status else {"reason": reason}
        payload["avoid"] = avoid
        calls = [{"id": "request-stop", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(payload)}}]
        if outcome == "mixed":
            calls.append({"id": "premature-finish", "type": "function", "function": {
                "name": "finish", "arguments": json.dumps({"status": "success", "summary": "done"})}})
        return 200, {"choices": [{"message": {"content": "", "tool_calls": calls}}]}

    stats = run_openai_agent("ACTOR_PRIVATE_HISTORY", [], tools, model="offline-actor", base_url="offline",
                             api_key=None, max_turns=3, budget_s=240, out_dir=tmp_path / "run",
                             transport=post, retries=0, should_stop=lambda: external_stop,
                             review_plan=lambda: {**plan, "task_instruction": task, "goal": task},
                             execution_reviewer=False, execution_reviewer_model="another-model",
                             execution_reviewer_reasoning_effort="high", execution_reviewer_max_tokens=4096,
                             extra_body={"max_completion_tokens": 8192, "reasoning_effort": "low"})
    expected_review = outcome not in ("no_image", "mixed")
    assert len(reviews) == stats["give_up_requests"] == int(expected_review)
    assert stats["review_requests"] == 0 and not stats["errors"]
    if expected_review:
        body, timeout = reviews[0]
        assert body["model"] == "another-model" and body["reasoning_effort"] == "high"
        assert body["max_completion_tokens"] == 4096 and "max_tokens" not in body and 89 < timeout <= 90
        context, image = body["messages"][1]["content"]
        evidence = json.loads(context["text"])
        assert evidence["state"] == state and evidence["plan"] == plan and evidence["task"] == task
        assert evidence["give_up_reason"] == reason and evidence["home_avoid"] == avoid
        assert image["image_url"]["url"].startswith("data:image/jpeg") and "ACTOR_PRIVATE_HISTORY" not in str(body)
        assert sequence[:2] == ["actor", "review"]
    expected_home = outcome in ("approved", "blocked_home", "truncated_home")
    assert [item for item in sequence if isinstance(item, tuple)] == ([("home", "both", avoid)] if expected_home else [])
    if outcome == "approved":
        assert tools.finish["status"] == "abandoned" and tools.finish["home"]["reached"]
        assert tools.finish["give_up_review"]["approved"] and tools.finish["summary"] == reason
        assert stats["requests"] == 2 and stats["input_tokens"] == 11 and stats["output_tokens"] == 5
    else:
        assert tools.finish is None
        if outcome == "mixed":
            assert len(actor_feedback) == 2 and all("alone" in f["error"] for f in actor_feedback)
        elif outcome != "episode_over":
            feedback = actor_feedback[0]
            assert "model" not in feedback["give_up_review"]
            assert feedback["give_up_review"]["approved"] is expected_home
            if outcome == "denied":
                assert feedback["give_up_review"]["reason"] == "Inspect the far edge."
            if expected_home:
                assert "error" in feedback and "home" in feedback


def test_review_reports_obstruction_even_within_pose_tolerance(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    _motion(robot, "grip", dict(arm="left", gripper=1), [.3, .12])
    move = _motion(robot, "move_pose", dict(arm="left", gripper=0), [.09, .04],
                   reached=True, blocked="arm stopped short")
    result = tools._attach_images({}, True, {}, [move])
    caption = result.image_contexts[-1]["grasp_review"]
    assert "blocked within pose tolerance (arm stopped short)" in caption
    assert "target reached" not in caption
    assert "Measured opening" in caption


def _blocked_return(robot):
    from .test_scene_memory import box, call

    ledger = robot._ledger
    ledger.memory.declare(["part"])
    ledger.memory.sync_plan(dict(next_id=1, milestones=[
        dict(id=1, target="Move a part.", status="active", refs=["part"])]))
    ledger.memory.step = 1
    box(ledger, "part")
    return call(ledger, "preview_home", {"arm": "both"}, dict(
        feasible=False, collision=dict(arm="left", body="gripper", obstacle="part",
                                       clearance_mm=-2.8, path_progress=0.)))


@pytest.mark.parametrize("case", ["allowed", "unloaded_unknown", "early", "late", "load", "grasp", "support",
                                  "single", "avoid", "custom", "motion", "edit", "preview", "incomplete"])
def test_stationary_review_requires_current_start_collision_and_unladen_arms(robot, case):
    from GCWM.execution_review import blocked_home_evidence
    from .test_scene_memory import box, call, close

    home = _blocked_return(robot)
    ledger = robot._ledger
    state = dict(step=1, left_gripper=.996, right_gripper=1., truncated=False)
    avoid = []
    if case == "unloaded_unknown":
        del state["right_gripper"]
    elif case == "early":
        state["left_gripper"] = .68
    elif case == "late":
        home.summary["collision"]["path_progress"] = .12
    elif case in ("grasp", "support", "load"):
        if case == "grasp":
            close(ledger, name="part")
        elif case == "support":
            call(ledger, "hold", dict(arm="right", active=True))
        else:
            call(ledger, "scene", dict(op="payload", arm="right", size=[.05]*3))
        call(ledger, "preview_home", home.kwargs, home.summary)
    elif case == "single":
        home.kwargs["arm"] = "left"
    elif case == "avoid":
        avoid = [[[0, 0, 0], [1, 1, 1]]]
    elif case == "custom":
        home.kwargs["avoid"] = [[[0, 0, 0], [1, 1, 1]]]
    elif case == "motion":
        call(ledger, "wait", {}, dict(step=2), n=1)
        state["step"] = 2
    elif case == "edit":
        box(ledger, "part", x=.2)
    elif case == "preview":
        call(ledger, "preview_routes", {}, dict(feasible=True))
    elif case == "incomplete":
        home.summary["collision"].pop("clearance_mm")
    assert bool(blocked_home_evidence(ledger, state, avoid)) == (case == "allowed")


@pytest.mark.parametrize("case", ["approved", "declined", "conflicting", "bad_first", "bad_second",
                                  "changed_view", "new_preview", "changed_plan"])
def test_repeated_stop_requires_independent_stationary_verdict(robot, tmp_path, monkeypatch, case):
    from GCWM.execution_review import GIVE_UP_PROMPT, STATIONARY_REVIEW_PROMPT
    from .test_scene_memory import call

    home = _blocked_return(robot)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    state = dict(step=1, left_gripper=.996, right_gripper=1., truncated=False)
    monkeypatch.setattr(robot, "_summary_dict", lambda: state)
    monkeypatch.setattr(robot, "_last_state", SimpleNamespace(task="Move a part."))
    plan = dict(milestone_id=1)
    reviews, actor, motion = [], [], []
    monkeypatch.setattr(robot, "home", lambda **k: motion.append(k))

    def post(url, body, timeout):
        if "tools" in body:
            actor.append(len(actor)+1)
            if len(actor) == 2:
                if case == "new_preview":
                    call(robot._ledger, "preview_home", home.kwargs, home.summary)
                elif case == "changed_plan":
                    plan["milestone_id"] = 2
                elif case == "changed_view":
                    original = robot._backend._capture.snapshot(1)
                    monkeypatch.setattr(robot._backend._capture, "snapshot",
                                        lambda step: {**original, "cam_head": original["cam_left_wrist"]})
            reply = {"tool_calls": [{"id": f"stop-{len(actor)}", "type": "function", "function": {
                "name": "give_up", "arguments": json.dumps(dict(reason=f"Blocked again {len(actor)}"))}}]}
        else:
            reviews.append(body["messages"][0]["content"])
            if len(reviews) == 1:
                result = {} if case == "bad_first" else dict(approved=False, reason="No safe return.")
            else:
                result = dict(stop_in_place=case != "declined", reason="Obstruction confirmed.")
                if case == "conflicting":
                    result["approved"] = True
                if case == "bad_second":
                    result["stop_in_place"] = "true"
            reply = {"content": json.dumps(result)}
        return 200, {"choices": [{"message": reply}]}

    stats = run_openai_agent("Move a part.", [], tools, model="offline", base_url="offline", api_key=None,
                             transport=post, retries=0, max_turns=4, budget_s=120, review_plan=lambda: plan,
                             should_stop=lambda: len(actor) >= 3, out_dir=tmp_path / "run")
    expected = case not in ("bad_first", "changed_view", "new_preview", "changed_plan")
    assert reviews[:2] == [GIVE_UP_PROMPT, STATIONARY_REVIEW_PROMPT if expected else GIVE_UP_PROMPT]
    assert not motion and tools.finish is None and not any(r.stateful for r in robot._ledger.records)
    if case == "approved":
        assert stats["status"] == "blocked" and stats["blocked_reason"] == "Obstruction confirmed."
        assert len(actor) == stats["give_up_requests"] == 2
    else:
        assert stats["status"] != "blocked" and "blocked_reason" not in stats


@pytest.mark.parametrize("has_milestone", [True, False])
def test_give_up_sees_new_previews_even_without_another_motion(robot, tmp_path, monkeypatch, has_milestone):
    work = tmp_path / "work"
    tools = ArmToolkit(robot, workspace=work, images="on-sim-step", feedback="pure")
    recorder = MilestoneRecorder(robot, work, tmp_path / "run")
    tools.milestone_recorder = recorder
    plan = {"milestone_id": 1, "milestone_hint": "Take the load", "milestone_target": "load held"} if has_milestone else {}
    monkeypatch.setattr(recorder, "context", lambda: plan)
    monkeypatch.setattr(robot, "_summary_dict", lambda: {"step": 1, "truncated": False})
    monkeypatch.setattr(robot, "_last_state", SimpleNamespace(task="Take the load."))

    def preview(name, args):
        assert name == "preview_both"
        return {"feasible": False, "collision": {"arm": "right", "body": "gripper", "obstacle": "guard"}}

    monkeypatch.setattr(robot._backend, "execute_tool", preview)
    probe = "robo.preview_both({'hold': True}, {'xyz': [0.2, 0.1, %s]})"
    actions = iter([("python", {"code": "robo.preview_focus('load', 'pinch')\n" + probe % ".8"}),
                    ("give_up", {"reason": "The approach is obstructed."}),
                    ("python", {"code": probe % ".82"}),
                    ("give_up", {"reason": "Both heights are obstructed."})])
    reviews = []

    def post(url, body, timeout):
        if "tools" in body:
            name, args = next(actions)
            message = {"tool_calls": [{"id": f"{name}-{len(reviews)}", "type": "function", "function": {
                "name": name, "arguments": json.dumps(args)}}]}
        else:
            reviews.append(json.loads(body["messages"][1]["content"][0]["text"]))
            message = {"content": json.dumps({"approved": False, "reason": "Try another approach."})}
        return 200, {"choices": [{"message": message}]}

    run_openai_agent("Sort the load.", [], tools, model="offline", base_url="offline", api_key=None,
                     transport=post, retries=0, max_turns=5, budget_s=120, review_plan=recorder.context,
                     should_stop=lambda: len(reviews) == 2, out_dir=tmp_path / "run")
    assert len(reviews) == 2
    assert all("recent_actions" not in review for review in reviews)
    for count, review in enumerate(reviews, 1):
        attempts = review["preview_history"]
        assert {entry["target"] for entry in attempts} == {"load"}
        assert sum(entry["failed"] for entry in attempts) == count


def test_expert_remembers_only_observed_failures_for_the_active_milestone(robot, tmp_path, monkeypatch):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    actions = iter(["first", "repeat", "unclear", "switch", "other", "return", "finish"])
    plan = {"milestone_id": 1}
    steps = {"first": 1, "repeat": 2, "unclear": 3, "other": 4}
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, "PNG")
    feedback, expert_inputs = [], []

    def execute(name, args):
        if name == "finish":
            tools.finish = {"status": "stuck"}
            return ArmResult({})
        action = args["code"]
        if action in ("switch", "return"):
            plan["milestone_id"] = 2 if action == "switch" else 1
            return ArmResult({})
        return ArmResult({"images": ["view.png"]}, [buffer.getvalue()],
                         review_images={steps[action]: "view.png"})

    def post(url, body, timeout):
        if "tools" in body:
            previous = [m for m in body["messages"] if m["role"] == "tool"]
            if previous:
                feedback.append(json.loads(previous[-1]["content"]))
            action = next(actions)
            fn = {"name": "finish" if action == "finish" else "python",
                  "arguments": json.dumps({"code": action})}
            reply = {"content": "test intent", "tool_calls": [{"id": action, "type": "function", "function": fn}]}
        else:
            context = json.loads(body["messages"][1]["content"][0]["text"])
            expert_inputs.append(context)
            step = context["step"]
            failure = {"approach": "same contact" if step != 2 else "rephrased contact",
                       "evidence": "object stayed on support", "retry_if": "contact changes",
                       "repeat_of": 1 if step == 2 else None}
            reply = {"content": json.dumps({"advice": "inspect contact",
                                             "failure": None if step == 3 else failure})}
        return 200, {"choices": [{"message": reply}]}

    monkeypatch.setattr(tools, "execute_tool", execute)
    stats = run_openai_agent("test", [], tools, model="offline", base_url="offline", api_key=None,
                             max_turns=12, budget_s=60, out_dir=tmp_path / "run", transport=post,
                             execution_reviewer=True, review_plan=lambda: dict(plan))
    assert stats["review_requests"] == 4
    assert [len(item.get("prior_failures", [])) for item in expert_inputs] == [0, 1, 1, 0]
    assert feedback[0]["execution_review"]["failed_approach"]["attempts"] == 1
    assert feedback[1]["execution_review"]["failed_approach"]["attempts"] == 2
    assert "failed_approach" not in feedback[2]["execution_review"]
    assert "prior_failed_approaches" not in feedback[3]
    recalled = feedback[5]["prior_failed_approaches"]
    assert recalled["milestone_id"] == 1 and [e["step"] for e in recalled["entries"]] == [1]
    saved = json.loads((tools.workspace / "harness/failed_approaches.json").read_text())
    assert [e["last_step"] for e in saved["1"]] == [2]
    assert [e["step"] for e in saved["2"]] == [4]


def test_late_failed_check_uses_its_milestone_even_after_switch():
    previous, current = {"milestone_id": 1}, {"milestone_id": 2}
    result = ArmResult({}, image_contexts=[{"source": {"native_step": 9},
                                            "milestone": {"id": 1, "issue": "failed"}}])
    assert reviewed_plan(result, 9, previous, current)["milestone_id"] == 1
    assert reviewed_plan(result, 10, previous, current).get("milestone_id") is None


def test_paired_review_uses_only_the_milestone_linked_to_the_blocked_arm():
    arms = {"left": {"reached": True, "blocked": True, "dist_to_target_m": .009, "tcp_xyz": [.1, 0., 1.]},
            "right": {"reached": True, "opening_before": .35, "opening": .19}}
    record = CallRecord(0, "move_both", {"left": {"xyz": [0, 0, 1]}, "right": {"xyz": [1, 0, 1]}},
                        0, 1, True, True, summary={"step": 3, "blocked": True, "arms": arms})
    current = {"milestone_id": 4}
    result = ArmResult({})
    assert "milestone_id" not in reviewed_plan(result, 3, current, current, [record])
    result.image_contexts.append({"source": {"native_step": 3}, "milestone": {
        "id": 5, "issue": "failed", "verification": {"ok": False, "arm": "left"},
    }})
    plan = reviewed_plan(result, 3, current, current, [record])
    messages = review_messages(result, 3, "view.jpg", {}, "place", plan, [record], [])
    evidence = json.loads(messages[-1]["content"][0]["text"])
    assert evidence["milestone_id"] == evidence["checks"][0]["id"] == 5
    assert evidence["checks"][0]["arm"] == "left"
    assert evidence["recent_actions"][0]["outcome"]["arms"] == arms


def test_execution_review_preserves_a_distinct_goal_and_omits_empty_fields():
    task = "Follow the observed order. " * 14 + "Close the box."

    def context(goal):
        messages = review_messages(ArmResult({}), 0, None, None, "",
                                   {"goal": goal, "task_instruction": task}, [], [])
        return json.loads(messages[1]["content"][0]["text"])

    assert context(task) == {"task_instruction": task, "step": 0}
    for goal in (task[:300], task + " Keep the last item supported."):
        assert context(goal)["goal"] == goal


def test_late_verification_skips_empty_motion_and_respects_release(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    _motion(robot, "move_both", dict(left=dict(gripper=1), right=dict(gripper=-1)), [.6, .2])
    lift = _motion(robot, "move_pose", dict(arm="right", gripper=0), [.2, .2], reached=True)
    assert len(tools._attach_images({}, True, {}, [lift]).images) == 1
    _motion(robot, "move_pose", dict(arm="left", gripper=-1), [], reached=False, ik_error="unreachable")
    checkpoint = {"checkpoint_id": "check_1", "source": {"native_step": 4},
                  "milestone": {"name": "lift", "status": "active", "verification": {"ok": False}}}
    tools.image_context_provider = lambda: [("check.png", b"checkpoint", "overview", checkpoint)]
    result = tools.execute_tool("python", {"code": "pass"})
    assert result.result["images"] == ["check.png", "grasp_0002_0003_review.jpg"]
    text = result.image_contexts[-1]["grasp_review"]
    assert "Left close command at step 2" in text and "step 4 move_pose no motion (unreachable)" in text
    assert "Right close command" not in text
    release = _motion(robot, "grip", dict(arm="left", gripper=-1), [.4, 1])
    assert len(tools._attach_images({}, True, {}, [release]).images) == 1
    assert tools._error_review(5, {}, {})[0] == "step_0005_error_review.jpg"


def test_regrasp_resets_history_and_narrowing_during_other_arm_motion_triggers_review(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    _motion(robot, "grip", dict(arm="left", gripper=1), [.04, 0])
    _motion(robot, "grip", dict(arm="left", gripper=-1), [.5, 1])
    _motion(robot, "grip", dict(arm="left", gripper=1), [.5, .24])
    move = _motion(robot, "move_pose", dict(arm="right", gripper=0), [.19, .15], reached=True)
    result = tools._attach_images({}, True, {}, [move])
    assert result.result["images"][-1] == "grasp_0004_0005_review.jpg"
    assert "opening narrowed" in result.image_contexts[-1]["grasp_review"]
    move = _motion(robot, "move_pose", dict(arm="right", gripper=0), [.15, .14], reached=True)
    assert len(tools._attach_images({}, True, {}, [move]).images) == 1
    tools._image_return_override = "none"
    move = _motion(robot, "move_pose", dict(arm="right", gripper=0), [.12, 0], reached=True)
    assert tools._attach_images({}, True, {}, [move]).images == []
