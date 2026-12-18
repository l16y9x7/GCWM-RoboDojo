"""Exercise the argument snippets in the actual Lite guide without moving the robot."""

import ast
import importlib
import inspect
import re

import pytest

from GCWM.lite_prompt import API_COMMENTS, MOTION, ROLE
from GCWM.robots import get_adapter
from GCWM.scene_memory import SceneMemory

from .test_harness import episode_harness  # noqa: F401
from .test_robodojo_colour import _insertion_views, _measured_insert_case
from .test_robodojo_colour import world as _world
from .test_transport_preview import _plan
from .test_transport_preview import station as _station

station = _station
world = _world


def _example(method):
    args, = re.findall(r"`([^`]+)`", API_COMMENTS[method])
    return f"robo.{method}({args})"


def test_lite_plan_examples_reopen_only_disturbed_outcomes(episode_harness):  # noqa: F811
    scene = SceneMemory()
    scene.lite_mode = True
    ids = scene.declare(["part", "support"])
    importlib.import_module("harness.events").bind(
        lambda kind, _: {"verdict": "approved"} if kind == "milestone.accept" else None, scene=scene)
    plan, verify = episode_harness.Plan(), episode_harness.Verify()
    mid = plan.add_milestone(target="initial", refs=[ids["part"]])["id"]
    other = plan.add_milestone(target="unrelated", refs=[ids["support"]])["id"]
    plan.set_next(mid)
    env = dict(plan=plan, verify=verify, mid=mid, obj=ids["part"], dest=ids["support"],
               text="supported", why="new support", r={"reached": True})

    def run(method):
        expression, = re.findall(rf"^({re.escape(method)}\(.*?\))", ROLE, re.M)
        return eval(expression, env)

    run("plan.set_goal")
    state = run("plan.show")
    assert state["goal"] == "supported" and state["next_id"] == mid
    assert run("plan.revise")["changes"]["target"] == "supported"
    assert run("plan.mark")["status"] == "active"
    assert run("verify.check_result")["plan_status"] == "active"
    assert run("verify.recent")[-1]["kind"] == "primitive_result"
    assert verify.check(mid, ok=True, evidence="resting on support")["accepted"]
    assert verify.check(other, ok=True, evidence="clear")["accepted"]
    assert run("plan.recheck")["reopened"] == [mid]
    assert plan.show()["next_id"] == mid
    assert [m["status"] for m in plan.show(compact=True)] == ["active", "completed"]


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
    helper, = re.findall(r"`(def seg\(.*?)`", MOTION)
    if arm == "left":
        helper = helper.replace("left=dict(hold=True), right=p", "right=dict(hold=True), left=p")
    env = dict(robo=robo, name=plan["name"], arm=arm, closed_mm=plan["gap_mm"])
    exec(helper, env)
    example = _example("preview_transport")
    # Start with raw single-hand poses. Only the intended contacts in the
    # fixture need extra segment-level keywords beyond the guide example.
    steps = [*plan["approach"], *plan["carry"], plan["retreat"][0]]
    for key, step in zip(("pre", "entry", "lift", "via", "place", "back"), steps, strict=True):
        env[key] = step[arm]
        if "contact" in step:
            env[f"{key}_contact"] = step["contact"]
            example = example.replace(f"seg({key})", f"seg({key}, contact={key}_contact)")
    preview = eval(example, env)
    assert preview["feasible"] and preview["predicted_reached"]
    assert [s["stage"] for s in preview["stages"]][-2:] == ["release", "retreat"]
    assert scene.step_count == 0
