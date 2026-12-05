"""Exercise the native archive, the Python tool and actual request assembly offline."""
import base64
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from GCWM.arms import ArmToolkit
from GCWM.evidence import MilestoneRecorder
from GCWM.harness import build_harness_prompt
from GCWM.hosts.robodojo_native import NativeBackend, Steps
from GCWM.openai_runtime import _Transcript, run_openai_agent
from GCWM.play import build_prompt
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from GCWM.views import CAMERAS, _review_indices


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
    backend = NativeBackend(SimpleNamespace(state=steps, solved=lambda: False, _status=lambda: {}))
    return RobodojoOfficialColourRobot(backend)


def test_lookup_and_failure_review(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path, images="on-sim-step")
    record = SimpleNamespace(stateful=True, tool="move_pose", summary={"step": 1, "reached": False})
    result = tools._attach_images({}, True, {}, [record])
    assert result.result["images"] == [
        "step_0001_sim_008_overview.jpg", "step_0001_error_review.jpg",
    ]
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


def test_real_request_layout_and_explicit_lookup(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    card = SimpleNamespace(max_env_steps=100, render=lambda: "Offline task")
    prompt = build_harness_prompt(build_prompt(card, budget_s=60, images="on-sim-step"))
    flat = " ".join(prompt.split())
    assert "look one milestone ahead" in flat
    assert "shorter independent segment" in flat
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
             ("finish", {"status": "stuck", "summary": "offline check"})]
    seen = []

    def post(url, body, timeout_s):
        # Both the opening overview and calibration stay in the prefix.
        assert sum(str(m.get("content")).count("# Fixed camera intrinsics")
                   for m in body["messages"]) == 1
        seen.append([part["image_url"]["url"] for msg in body["messages"]
                     if isinstance(msg.get("content"), list) for part in msg["content"]
                     if part["type"] == "image_url"])
        name, args = calls.pop(0)
        call = {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return 200, {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [call]}}]}

    run_openai_agent(prompt, initial, tools, model="offline", base_url="http://localhost/v1",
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
             ("finish", {"status": "stuck", "summary": "offline check"})]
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
