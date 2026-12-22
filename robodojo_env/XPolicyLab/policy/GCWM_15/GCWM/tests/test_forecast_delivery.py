"""A forecast belongs to its candidate and endpoint, never to the next motion."""
import json
from copy import deepcopy

import pytest

from GCWM.arms import ArmToolkit
from GCWM.openai_runtime import _Transcript, run_openai_agent

from .test_delivery_lookahead import _setup
from .test_placement_preview import _unreachable
from .test_route_options import _setup as _loaded
from .test_transport_preview import station  # noqa: F401


def _cells(station, tmp_path, arm="left"):
    robot, host, _ = station
    host.state.on_delivery([dict(step=0, images={"cam_head": None})])()
    plan = _unreachable(robot, arm)
    return ArmToolkit(robot, workspace=tmp_path / "work", images="on-demand", feedback="pure"), plan


@pytest.mark.parametrize("arm", ["left", "right"])
def test_forecast_keeps_original_candidate_after_later_search(station, tmp_path, arm):
    tools, plan = _cells(station, tmp_path, arm)
    other = deepcopy(plan)
    other["carry"][-1][arm]["xyz"][1] = .25
    code = (f"p=robo.preview_transport(**{plan!r})\n"
            "p['goal_preview']['planned_center_m'][0] += 0.5\n"
            f"q=robo.preview_transport(**{other!r}, relative_to='stand', overlay=False)\n"
            "print(q['failed_stage'])")
    reply = tools.execute_tool("python", {"code": code})
    assert reply.ok and "approach" in reply.result["stdout"], reply.result
    note, = reply.result["goal_preview"]
    assert note["planned_center_m"] == pytest.approx(plan["carry"][-1][arm]["xyz"])
    assert note["step"] == 0 and note["preview"] == 1 and note["arm"] == arm
    ctx, = reply.image_contexts
    assert ctx["automatic"] and note["point_ik_miss"]["place"] in ctx["forecast"]
    assert len(reply.images) == 1
    again = tools.execute_tool("python", {"code": code})
    assert not again.images and station[2].step_count == 0


def test_forecast_no_duplicate_snapshot_when_actor_mutates_result(station, tmp_path):
    tools, plan = _cells(station, tmp_path)
    code = (f"p=robo.preview_transport(**{plan!r})\n"
            "p['goal_preview']['planned_center_m'][0] += 0.5\n"
            "p['goal_preview']['point_ik_miss'].clear()\nprint('ok')")
    reply = tools.execute_tool("python", {"code": code})
    note, = reply.result["goal_preview"]
    assert note["planned_center_m"] == pytest.approx(plan["carry"][-1]["left"]["xyz"])
    assert "place" in note["point_ik_miss"]


@pytest.mark.parametrize("explicit", [False, True])
def test_motion_drops_automatic_forecast_but_dates_manual_one(station, tmp_path, explicit):
    tools, plan = _cells(station, tmp_path)
    code = (f"p=robo.preview_transport(**{plan!r}, overlay={True if explicit else None})\n"
            "robo.show('cam_head')\nrobo.wait(1)")
    reply = tools.execute_tool("python", {"code": code})
    assert reply.ok and station[2].step_count == 1, reply.result
    assert "goal_preview" not in reply.result
    assert len(reply.images) == 1 + explicit, str(reply.result)[:540]
    assert any("cam_head" in x for x in reply.result["images"])
    captions = [c["forecast"] for c in reply.image_contexts if c and "forecast" in c]
    if explicit:
        assert len(captions) == 1 and captions[0].startswith("Historical, before motion.")
        assert "step 0" in captions[0]
    else:
        assert not captions


def test_passed_delivery_retires_earlier_auto_goal(station, tmp_path):
    bot, host, env = station
    host.state.on_delivery([dict(step=0, images={"cam_head": None})])()
    good = _setup(bot)
    bad = deepcopy(good)
    for item in bad["carry"][1:] + bad["retreat"]:
        item["right"]["xyz"][1] = .22
    tools = ArmToolkit(bot, workspace=tmp_path / "work", images="on-demand", feedback="pure")
    program = (f"p=robo.preview_transport(**{bad!r})\n"
               f"q=robo.preview_transport(**{good!r})\n"
               "print(p['goal_preview']['overlay'],q['feasible'])")
    reply = tools.execute_tool("python", {"code": program})
    assert "planned vs IK only True" in reply.result["stdout"], reply.result
    assert not reply.images and "goal_preview" not in reply.result and not env.step_count


def test_forecast_caption_is_retired_with_image(station, tmp_path):
    tools, plan = _cells(station, tmp_path)
    result = tools.execute_tool("python", {"code": f"p=robo.preview_transport(**{plan!r})"})
    tr = _Transcript(tmp_path / "transcript", lite_mode=True)
    tr.add({"role": "user", "content": "origin"}, list(zip(result.result["images"], result.images)),
           image_contexts=result.image_contexts, caption_views=True)
    part, = tr._image_parts
    assert not part.milestone_key()
    assert "Forecast only" in part.annotation["text"]
    assert result.result["goal_preview"][0]["point_ik_miss"]["place"] in part.annotation["text"]
    tr._remove_images([part])
    assert "Forecast only" not in str(tr.request_messages())


def test_clearance_profile_is_tied_to_its_route(station):
    bot, _, _ = station
    pair = _loaded(station, "left")
    r = bot.preview_both(**pair)
    r["height_check"]["obstacle"] = "edited"
    search, memory = bot._ledger.preview_search, bot._ledger.memory
    queued = bot._take_show_requests()
    sent, contexts = search.delivery(memory, queued, {})
    assert sent and "O1" in contexts[sent[0][0]]["forecast"]
    assert search.route_advice["height_check"]["obstacle"] == "O1"
    search.route_advice = None
    assert search.delivery(memory, queued, {}) == ([], {})


@pytest.mark.parametrize("explicit", [False, True])
def test_auto_forecast_never_skips_queued_python(station, tmp_path, explicit):
    tools, plan = _cells(station, tmp_path)
    code = f"p=robo.preview_transport(**{plan!r}, overlay={True if explicit else None})"
    reports = {}

    def call(name, ident, **kwargs):
        fn = dict(name=name, arguments=json.dumps(kwargs))
        return dict(id=ident, type="function", function=fn)

    turns = iter([
        [call("python", "first", code=code), call("python", "second", code="print('continue')")],
        [call("finish", "end", status="success", summary="done")],
    ])

    def post(url, body, timeout):
        reports.update({m["tool_call_id"]: json.loads(m["content"])
                        for m in body["messages"] if m["role"] == "tool"})
        return 200, {"choices": [{"message": {"content": "", "tool_calls": next(turns)}}]}

    run_openai_agent("scene", [], tools, model="offline", base_url="offline", api_key=None,
                     max_turns=4, budget_s=60, out_dir=tmp_path / "run", transport=post,
                     lite_mode=True, retries=0)
    assert reports["first"]["goal_preview"][0]["point_ik_miss"]["place"]
    if explicit:
        assert reports["second"]["skipped_after"] == "first"
    else:
        assert "images" not in reports["first"]
        assert "overlay" not in reports["first"]["goal_preview"][0]
        assert reports["second"]["stdout"].strip() == "continue"
