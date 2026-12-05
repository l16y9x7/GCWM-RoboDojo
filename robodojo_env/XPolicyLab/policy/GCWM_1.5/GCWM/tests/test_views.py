"""Exercise the native archive, the Python tool and actual request assembly offline."""
import base64
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from GCWM.arms import ArmToolkit
from GCWM.hosts.robodojo_native import NativeBackend, Steps
from GCWM.openai_runtime import _Transcript, run_openai_agent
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
    assert Image.open(io.BytesIO(review)).size == (640, 264)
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
    assert set(frames[0]["images"]) == {"cam_head"}
    assert set(frames[1]["images"]) == set(CAMERAS)
    assert robot.image("cam_head", step=1)[0, 0].tolist() == [7, 7, 7]
    assert (folder / "sim_004/cam_head.png").is_file()
    assert (folder / "sim_001/cam_left_wrist.png").is_file()
    assert len(json.loads((folder / "frames.json").read_text())) == 8
    robot.show("cam_head", step=1, sim_step=1)
    assert len(robot._take_show_requests()) == 1
    with pytest.raises(ValueError, match="unavailable"):
        robot.show("cam_left_wrist", step=1, sim_step=1)
    with pytest.raises(ValueError, match="unavailable"):
        robot.show("cam_head", step=1, sim_step=4)
    with pytest.raises(IndexError, match="unavailable"):
        robot.sim_frames(1, sim_step=4)
    with pytest.raises(ValueError, match="unavailable"):
        robot.artifact("../sim_004/cam_head.png", step=1)
    with pytest.raises(ValueError, match="unavailable"):
        robot.show(step=1, sim_step=99)


def test_real_request_layout_and_explicit_lookup(robot, tmp_path):
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    initial = [tmp_path / "steps/0000" / (c + ".png") for c in CAMERAS]
    calls = [("python", {"code": "robo.show('cam_right_wrist', step=0)", "image_return": "none"}),
             ("finish", {"status": "stuck", "summary": "offline check"})]
    seen = []

    def post(url, body, timeout_s):
        seen.append([part["image_url"]["url"] for msg in body["messages"]
                     if isinstance(msg.get("content"), list) for part in msg["content"]
                     if part["type"] == "image_url"])
        name, args = calls.pop(0)
        call = {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return 200, {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [call]}}]}

    run_openai_agent("test", initial, tools, model="offline", base_url="http://localhost/v1",
                     api_key=None, max_turns=3, budget_s=10, out_dir=tmp_path / "run",
                     transport=post, nudges=0, initial_image_cameras=list(CAMERAS),
                     history_image_cameras=["cam_head"], history_milestones_only=True)
    assert list(map(len, seen)) == [1, 1]
    assert seen[0][0].startswith("data:image/jpeg;base64,")
    assert seen[1][0].startswith("data:image/png;base64,")
    assert base64.b64decode(seen[1][0].split(",")[1]) == initial[2].read_bytes()
    # The overview left context in request 2. Its original views stay available.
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
    with pytest.raises(ValueError, match="unavailable"):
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
    # The budget drops the milestone before transmission. Only the head review survives.
    transcript.enforce_image_limit(1)
    transcript.publish()
    assert len(list((tmp_path / "images").iterdir())) == 2
    # The dropped checkpoint cannot grant access to a distinct final snapshot.
    assert robot.image("cam_head", step=1)[0, 0].tolist() == [7, 7, 7]
    with pytest.raises(ValueError, match="unavailable"):
        robot.image("cam_right_wrist", step=1)
    assert [f["sim_step"] for f in robot.sim_frames(1)] == [1, 8]
    again = tools.execute_tool("python", {"code": "pass"})
    assert again.result["images"] == ["check.png"]
