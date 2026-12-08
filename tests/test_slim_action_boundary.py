"""A model reply cannot submit dependent robot actions before seeing feedback."""

from __future__ import annotations

import base64
import io
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from PIL import Image

from XPolicyLab.policy.SlimRoboHarness.runtime._robot import ObservationRequired, RobotBase
from XPolicyLab.policy.SlimRoboHarness.runtime.arms import ArmToolkit
from XPolicyLab.policy.SlimRoboHarness.runtime.openai_runtime import run_openai_agent


def _png(color=(20, 80, 120)):
    stream = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(stream, format="PNG")
    return stream.getvalue()


class Backend:
    def __init__(self):
        self.actions = []
        self.image_available = True
        self.fail_action = False

    def execute_tool(self, name, arguments):
        if name != "view_env_state":
            self.actions.append(name)
            if self.fail_action:
                raise RuntimeError("backend connection lost after dispatch")
        return {
            "step": len(self.actions), "state": {},
            "log": {"result": {"ok": True}},
        }

    def artifact(self, name, *, step=-1):
        if not self.image_available:
            raise OSError("camera unavailable")
        return _png()

    def sim_frames(self, *, step=-1):
        return []  # Exercise final-image fallback when the bridge has no frames.

    def solved(self):
        return False

    def env_steps(self):
        return 4 * len(self.actions)

    def cancel(self):
        pass


class Robot(RobotBase):
    CAMERAS = ("cam_head",)
    IMAGE_ARTIFACTS = {("cam_head", "high"): "head.png"}
    ON_MOTION_IMAGES = ("head.png",)

    def _state_from_envelope(self, envelope):
        return SimpleNamespace(step=envelope["step"], terminated=False, truncated=False)

    def _summary_dict(self):
        return {"step": len(self._backend.actions)}

    def move(self):
        return self._stateful("move_pose", {}, lambda payload: payload)

    def grip(self):
        return self._stateful("grip", {}, lambda payload: payload)

    def home(self):
        return self._stateful("home", {}, lambda payload: payload)


def _toolkit(tmp_path, *, images="none"):
    backend = Backend()
    toolkit = ArmToolkit(Robot(backend), workspace=tmp_path, images=images, feedback="pure")
    return toolkit, backend


def test_second_action_is_blocked_before_backend_and_ledger(tmp_path):
    toolkit, backend = _toolkit(tmp_path)
    toolkit.begin_decision_round()
    result = toolkit.execute_tool("python", {"code": "robo.move()\nrobo.grip()"})
    assert backend.actions == ["move_pose"]
    assert result.result["error"] == "observation_required"
    assert "ObservationRequired" in result.result["exception"]
    assert result.result["action_boundary"]["blocked_calls"] == 1
    assert [r.tool for r in toolkit.robo._ledger if r.stateful] == ["move_pose"]
    assert result.image_cameras == ["cam_head"]


def test_catching_boundary_does_not_restore_slot_and_readonly_work_continues(tmp_path):
    toolkit, backend = _toolkit(tmp_path)
    toolkit.begin_decision_round()
    result = toolkit.execute_tool("python", {"code": """
robo.move()
for attempt in range(3):
    try:
        robo.grip()
    except Exception as exc:
        print(exc)
saved = {"milestone": "in_progress", "step": robo.state().step}
print(saved)
"""})
    assert backend.actions == ["move_pose"]
    assert result.result["error"] == "observation_required"
    assert result.result["action_boundary"]["blocked_calls"] == 3
    assert toolkit._globals["saved"] == {"milestone": "in_progress", "step": 1}
    assert "in_progress" in result.result["stdout"]


def test_same_reply_multiple_python_calls_share_slot_but_next_reply_can_act(tmp_path):
    toolkit, backend = _toolkit(tmp_path)
    toolkit.begin_decision_round()
    first = toolkit.execute_tool("python", {"code": "robo.move()"})
    rejected = toolkit.execute_tool("python", {"code": "robo.grip()"})
    readonly = toolkit.execute_tool("python", {"code": "print(robo.state().step)"})
    assert first.images
    assert rejected.result["error"] == "observation_required"
    assert readonly.result["stdout"].strip() == "1"
    assert backend.actions == ["move_pose"]
    toolkit.begin_decision_round()
    resumed = toolkit.execute_tool("python", {"code": "robo.grip()"})
    assert backend.actions == ["move_pose", "grip"]
    assert "error" not in resumed.result


@pytest.mark.parametrize("images", ["none", "on-demand", "on-sim-step"])
def test_image_suppression_and_missing_bridge_frames_cannot_skip_observation(tmp_path, images):
    toolkit, backend = _toolkit(tmp_path, images=images)
    toolkit.begin_decision_round()
    result = toolkit.execute_tool("python", {"code": "robo.move()", "image_return": "none"})
    assert backend.actions == ["move_pose"]
    assert result.result["observation_forced"] is True
    assert result.image_cameras == ["cam_head"]
    assert result.images == [_png()]


def test_no_camera_keeps_lock_across_replies_until_observation_is_returned(tmp_path):
    toolkit, backend = _toolkit(tmp_path)
    backend.image_available = False
    toolkit.begin_decision_round()
    first = toolkit.execute_tool("python", {"code": "robo.move()"})
    assert first.result["observation_missing"]
    toolkit.begin_decision_round()
    rejected = toolkit.execute_tool("python", {"code": "robo.grip()"})
    assert rejected.result["error"] == "observation_required"
    assert backend.actions == ["move_pose"]
    backend.image_available = True
    observed = toolkit.execute_tool("python", {"code": "print(robo.state().step)"})
    assert observed.image_cameras == ["cam_head"]
    # Collecting images does not unlock actions in the current response.
    assert toolkit.execute_tool("python", {"code": "robo.grip()"}).result["error"] == "observation_required"
    toolkit.begin_decision_round()
    toolkit.execute_tool("python", {"code": "robo.grip()"})
    assert backend.actions == ["move_pose", "grip"]


def test_display_image_cannot_replace_missing_current_camera(tmp_path):
    toolkit, backend = _toolkit(tmp_path)
    backend.image_available = False
    toolkit._globals["saved_image"] = _png()
    toolkit.begin_decision_round()
    result = toolkit.execute_tool("python", {"code": "robo.move()\ndisplay(saved_image)"})
    assert result.image_cameras == [None]
    assert result.result["observation_missing"]
    toolkit.begin_decision_round()
    toolkit.execute_tool("python", {"code": "robo.grip()"})
    assert backend.actions == ["move_pose"]


def test_backend_exception_also_consumes_slot(tmp_path):
    toolkit, backend = _toolkit(tmp_path)
    backend.fail_action = True
    toolkit.begin_decision_round()
    toolkit.execute_tool("python", {"code": """
try:
    robo.move()
except Exception:
    pass
robo.grip()
"""})
    assert backend.actions == ["move_pose"]


def test_exception_has_machine_readable_code_and_home_is_one_api(tmp_path):
    toolkit, backend = _toolkit(tmp_path)
    toolkit.begin_decision_round()
    toolkit.execute_tool("python", {"code": "robo.home()"})
    with pytest.raises(ObservationRequired) as caught:
        toolkit.robo.move()
    assert caught.value.code == "observation_required"
    assert caught.value.payload["previous_tool"] == "home"
    assert backend.actions == ["home"]


def _reply(*calls):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "", "tool_calls": [
            {"id": call_id, "function": {"name": "python", "arguments": json.dumps(arguments)}}
            for call_id, arguments in calls
        ],
    }}]}


def test_model_round_boundary_survives_multiple_tools_and_http_retry(tmp_path):
    toolkit, backend = _toolkit(tmp_path / "workspace")
    replies = [
        (200, _reply(("first", {"code": "robo.move()", "image_return": "none"}),
                     ("blocked", {"code": "robo.grip()"}))),
        (503, {"error": {"message": "temporary outage"}}),
        (200, _reply(("next", {"code": "robo.grip()"}))),
        (200, {"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]}),
    ]
    requests = []
    rounds = []
    original = toolkit.begin_decision_round

    def begin():
        rounds.append(len(requests))
        original()

    toolkit.begin_decision_round = begin

    def transport(_url, body, _timeout):
        requests.append(deepcopy(body))
        return replies.pop(0)

    result = run_openai_agent(
        "Act in inspected stages.", [], toolkit,
        model="offline", base_url="http://provider.test/v1", api_key=None,
        max_turns=10, budget_s=30, out_dir=tmp_path / "run", transport=transport,
        nudges=0, retries=1,
    )
    assert result["status"] == "completed"
    assert backend.actions == ["move_pose", "grip"]
    assert rounds == [1, 3, 4]  # The failed second HTTP attempt did not reset the slot.
    messages = {message["tool_call_id"]: json.loads(message["content"])
                for message in requests[-1]["messages"] if message["role"] == "tool"}
    assert messages["blocked"]["error"] == "observation_required"
    assert "error" not in messages["next"]
    assert any(part.get("type") == "image_url"
               for message in requests[1]["messages"]
               if isinstance(message.get("content"), list) for part in message["content"])
    assert requests[1]["messages"] == requests[2]["messages"]


@pytest.mark.parametrize("image_cap", [1, 40])
def test_later_display_images_keep_correct_labels_and_required_camera(tmp_path, image_cap):
    toolkit, backend = _toolkit(tmp_path / "workspace")
    toolkit._globals["noise"] = _png((200, 0, 0))
    replies = [
        _reply(("motion", {"code": "robo.move()"}),
               ("displays", {"code": "for i in range(5):\n    display(noise)"})),
        {"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]},
    ]
    requests = []

    def transport(_url, body, _timeout):
        requests.append(deepcopy(body))
        return 200, replies.pop(0)

    result = run_openai_agent(
        "Act in inspected stages.", [], toolkit,
        model="offline", base_url="http://provider.test/v1", api_key=None,
        max_turns=10, budget_s=30, out_dir=tmp_path / "run", transport=transport,
        nudges=0, max_context_images=image_cap,
    )
    assert result["status"] == "completed"
    assert backend.actions == ["move_pose"]
    labelled = []
    labels = []
    for message in requests[1]["messages"]:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        labels.extend(part["text"] for part in content
                      if part.get("type") == "text" and part["text"].startswith("Image: "))
        for index, part in enumerate(content):
            if part.get("type") != "image_url":
                continue
            assert index and content[index - 1]["type"] == "text"
            labelled.append((content[index - 1]["text"], part["image_url"]["url"]))
    camera = "data:image/png;base64," + base64.b64encode(_png()).decode()
    assert labelled[-1] == (
        "Image: tool_call=motion; name=current_head.png; camera=cam_head", camera,
    )
    if image_cap == 1:
        assert len(labelled) == 1  # Dropped images must also lose their source labels.
    else:
        display = "data:image/png;base64," + base64.b64encode(_png((200, 0, 0))).decode()
        assert labelled[:-1] == [
            (f"Image: tool_call=displays; name=display_{index}.png; camera=display/unknown", display)
            for index in range(5)
        ]
    assert labels == [label for label, _ in labelled]


@pytest.mark.parametrize("image_cap", [0, -1])
def test_nonpositive_image_cap_is_rejected_before_releasing_action_slot(tmp_path, image_cap):
    toolkit, backend = _toolkit(tmp_path / "workspace")
    toolkit.begin_decision_round()
    toolkit.execute_tool("python", {"code": "robo.move()"})

    def transport(*_args):
        pytest.fail("invalid image cap must fail before an API request")

    with pytest.raises(ValueError, match="max_context_images must be at least 1"):
        run_openai_agent(
            "Act in inspected stages.", [], toolkit,
            model="offline", base_url="http://provider.test/v1", api_key=None,
            max_turns=10, budget_s=30, out_dir=tmp_path / "run", transport=transport,
            max_context_images=image_cap,
        )
    rejected = toolkit.execute_tool("python", {"code": "robo.grip()"})
    assert rejected.result["error"] == "observation_required"
    assert backend.actions == ["move_pose"]
