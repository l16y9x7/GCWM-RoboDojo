"""Return optional visual evidence hints without stopping the actor or granting access."""

import json

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_native as native
from GCWM.openai_runtime import run_openai_agent
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_contact_guide import _cell, _guides
from .test_robodojo_colour import Scene, Segmenter


def _setup(tmp_path, arm="right", *, images="on-sim-step", preview_first=True):
    env = Scene([])
    host = native.NativeToolkit(env, Segmenter(env), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    sign = 1 if arm == "right" else -1
    assert robot.move_to([sign * .21, -.15, .93], arm=arm, pitch=90, gripper=robot.CLOSE).reached
    axis = np.array([-sign * .32, .94742, 0.])
    axis /= np.linalg.norm(axis)
    entry = robot.state().arm(arm).tcp_pos + axis * .034
    args = dict(target=entry, direction=axis, depth=.068, tip_offset=axis * .028, arm=arm)
    if preview_first:
        robot.insert(**args, preview=True)
    tools = ArmToolkit(robot, workspace=tmp_path, images=images, feedback="pure")
    return tools, args, _cell(robot, arm, "insert", entry + axis * .055)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_lite_contact_guide_is_advisory_and_deduplicated_on_delivery(tmp_path, arm):
    tools, args, code = _setup(tmp_path, arm)
    robot, before = tools.robo, tools.robo._backend.env_steps()
    first = tools.execute_tool("python", {"code": f"print({code}['status']); print('continued')"})
    assert first.result["stdout"].splitlines() == ["uncertain", "continued"]
    assert "motion_pause" not in first.result
    assert "nearest stop ray" in first.result["contact_diagnostic"]
    assert "E = original entrance" in first.result["contact_guide"]
    label, = _guides(first)
    assert first.image_cameras == ["cam_head"]
    assert not first.review_images and not first.overview_sources
    # Failed delivery can retry, while an actual delivery suppresses relabels.
    retry = tools.execute_tool("python", {"code": code})
    assert _guides(retry) == [label]
    retry.on_sent[label]()
    again = tools.execute_tool("python", {"code": code.replace("stop", "rim")})
    assert not _guides(again)
    assert robot._backend._capture.delivered_endpoint_cameras(robot.state().step) == {"cam_head"}
    assert robot._contact_evidence.get((arm, "insert")) is None
    assert not robot.insert(**args, preview=True)["feasible"]
    assert robot._backend.env_steps() == before


def test_lite_guide_is_not_sent_if_the_same_cell_corrected_the_mark(tmp_path):
    tools, args, wrong = _setup(tmp_path)
    correct = _cell(tools.robo, "right", "insert", args["target"])
    reply = tools.execute_tool("python", {"code": f"print({wrong}['status'], {correct}['status'])"})
    assert reply.result["stdout"].strip() == "uncertain ready"
    assert not _guides(reply) and "contact_diagnostic" not in reply.result


def test_lite_guide_when_preview_first_reveals_a_conflicting_mark(tmp_path):
    tools, args, _ = _setup(tmp_path, preview_first=False)
    mark = _cell(tools.robo, "right", "insert", args["target"] - args["direction"] * .03)
    tools._globals["move"] = args
    code = f"print({mark}['status'], robo.insert(**move, preview=True)['feasible'])"
    reply = tools.execute_tool("python", {"code": code})
    assert reply.result["stdout"].strip() == "ready False", reply.result
    assert "nearest stop ray" in reply.result["contact_diagnostic"]
    assert len(_guides(reply)) == 1 and "motion_pause" not in reply.result


def test_lite_guide_reappears_after_movement_but_not_at_a_stale_endpoint(tmp_path):
    tools, args, code = _setup(tmp_path)
    first = tools.execute_tool("python", {"code": code})
    label, = _guides(first)
    first.on_sent[label]()
    before = tools.robo.state().step
    moved = tools.execute_tool("python", {"code": code + "\nrobo.wait(1)"})
    assert moved.result["motion"]["step"] > before
    assert not _guides(moved) and "contact_diagnostic" not in moved.result
    new = _cell(tools.robo, "right", "insert", args["target"] + args["direction"] * .055)
    retry = tools.execute_tool("python", {"code": new})
    assert len(_guides(retry)) == 1


def test_lite_guide_diagnosis_survives_filtered_print_and_changes_with_entry(tmp_path):
    tools, args, _ = _setup(tmp_path)
    robot = tools.robo
    step = robot.state().step
    diagnosis = "The marked edge misses the target."
    target = dict(entry=args["target"], diagnosis=diagnosis)
    anchors = [robot.state().right.tcp_pos]
    robot._ledger.contact_guide = (step, "right", target, anchors)
    first = tools._attach_images({"stdout": "uncertain"}, False, {}, [])
    assert first.result["contact_diagnostic"] == diagnosis
    label, = _guides(first)
    first.on_sent[label]()
    # New entry on the same image, even if it lands in the same 8-pixel display bin.
    target["entry"] = args["target"] + [.002, 0, 0]
    for where in ("stdout", "value"):
        again = tools._attach_images({where: {"reason": diagnosis}}, False, {}, [])
        assert "contact_diagnostic" not in again.result
        assert len(_guides(again)) == 1


@pytest.mark.parametrize("images", ["none", "on-demand"])
def test_lite_guide_obeys_automatic_image_policy(tmp_path, images):
    tools, _, code = _setup(tmp_path, images=images)
    reply = tools.execute_tool("python", {"code": code})
    assert not _guides(reply) and not reply.images
    assert "uncertain" in reply.result["value"]


@pytest.mark.parametrize("explicit_image", [False, True])
def test_lite_contact_guide_does_not_skip_queued_python(tmp_path, explicit_image):
    tools, _, code = _setup(tmp_path)
    if explicit_image:
        code += "\nrobo.show('cam_head')"
    reports = {}

    def call(name, ident, **kwargs):
        fn = dict(name=name, arguments=json.dumps(kwargs))
        return dict(id=ident, type="function", function=fn)

    turns = iter([
        [call("python", "first", code=code), call("python", "second", code="print('continue')")],
        [call("python", "retry", code=code)],
        [call("finish", "end", status="success", summary="done")],
    ])

    def post(url, body, timeout):
        reports.update({m["tool_call_id"]: json.loads(m["content"])
                        for m in body["messages"] if m["role"] == "tool"})
        return 200, {"choices": [{"message": {"content": "", "tool_calls": next(turns)}}]}

    run_openai_agent("scene", [], tools, model="offline", base_url="offline", api_key=None,
                     max_turns=4, budget_s=60, out_dir=tmp_path / "run", transport=post,
                     lite_mode=True, retries=0)
    if explicit_image:
        assert reports["second"]["skipped_after"] == "first"
        assert "contact_guide" in reports["first"]
    else:
        assert reports["second"]["stdout"].strip() == "continue"
        assert "contact_guide" not in reports["first"]
        assert not reports["first"].get("images")
        assert "contact_guide" in reports["retry"]
