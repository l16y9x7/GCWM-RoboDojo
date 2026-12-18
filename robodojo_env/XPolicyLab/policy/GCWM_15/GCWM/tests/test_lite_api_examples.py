"""Exercise the argument snippets in the actual Lite guide without moving the robot."""

import ast
import inspect
import re

import pytest

from GCWM.lite_prompt import API_COMMENTS
from GCWM.robots import get_adapter

from .test_robodojo_colour import _insertion_views, _measured_insert_case
from .test_robodojo_colour import world as _world
from .test_transport_preview import _plan
from .test_transport_preview import station as _station

station = _station
world = _world


def _example(method):
    args, = re.findall(r"`([^`]+)`", API_COMMENTS[method])
    return f"robo.{method}({args})"


@pytest.mark.parametrize("method", [
    "insert", "contact_check", "preview_transport", "approach_gap", "held_tip", "inspect_views",
])
def test_lite_api_examples_match_live_signatures(method):
    cls = get_adapter("robodojo_xpl_rgb").robot_cls
    call = ast.parse(_example(method), mode="eval").body
    kwargs = {k.arg: k.value for k in call.keywords}
    inspect.signature(getattr(cls, method)).bind(None, *call.args, **kwargs)


def test_lite_api_examples_use_live_results(world, tmp_path):
    robo, _, scene, tips, entries, args = _measured_insert_case(
        world, tmp_path, paired=False, register=False)
    robo._lite_mode = True
    start = scene.step_count
    views = _insertion_views(robo, tips, entries)["first"]
    cam = "cam_head"
    env = dict(robo=robo, arm="right", cam=cam, rc=views[cam][1], roi=(0, 0, 320, 240),
               s=robo.state().step, V=views, axis=args["direction"], inward=args["direction"],
               d=args["depth"], entry_xyz=args["target"])
    assert eval(_example("inspect_views"), env)["shown"] == 1
    assert eval(_example("held_tip"), env)["status"] == "measured"
    gap = eval(_example("approach_gap"), env)
    assert gap["gap_m"] == pytest.approx(.024, abs=.001)
    assert gap["error_m"] > 0 and len(gap["lateral_delta_xyz"]) == 3
    assert eval(_example("contact_check"), env)["status"] == "ready"
    preview = eval(_example("insert"), env)
    assert "feasible" in preview and "predicted_reached" in preview
    assert scene.step_count == start


@pytest.mark.parametrize("arm", ["left", "right"])
def test_lite_transport_example_checks_release_and_retreat(station, arm):
    robo, _, scene = station
    robo._lite_mode = True
    plan = _plan(robo, arm)
    env = dict(robo=robo, name=plan["name"], arm=arm, closed_mm=plan["gap_mm"],
               pre=plan["approach"][0], entry=plan["approach"][1], back=plan["retreat"][0])
    env["lift"], env["via"], env["place"] = plan["carry"]
    preview = eval(_example("preview_transport"), env)
    assert preview["feasible"] and preview["predicted_reached"]
    assert [s["stage"] for s in preview["stages"]][-2:] == ["release", "retreat"]
    assert scene.step_count == 0
