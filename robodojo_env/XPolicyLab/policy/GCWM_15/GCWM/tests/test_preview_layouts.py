"""Compare hypothetical support translations without authorizing executable motion."""

from copy import deepcopy

import pytest

from GCWM.hosts import robodojo_native as native
from GCWM.layout import layout_report, layout_routes, layout_shifts
from GCWM.preview_search import PreviewSearchStopped
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


@pytest.fixture
def setup(tmp_path):
    env = Scene([])
    host = native.NativeToolkit(env, Segmenter(env), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot.protect("base", [.25, 0., .785], [.10, .10, .04], .01)
    robot._ledger.set_context(cell=1)
    return robot, env


def segment(x=.25, y=0., z=.95, **angles):
    return dict(left=dict(hold=True), right=dict(xyz=[x, y, z], **(angles or dict(pitch=45))))


def test_group_layout_preserves_empty_space_and_live_geometry(setup):
    robot, env = setup
    robot.unprotect("base")
    for x, name in ((.18, "west"), (.32, "east")):
        robot.protect(name, [x, 0., .785], [.02, .12, .04], .001)
    robot.protect("middle", [.25, 0., .785], [.035] * 3, .001)
    robot.protect("post", [.18, -.095, .785], [.02] * 3, .001)
    original = robot.scene()
    report = robot.preview_layouts(["west", "east"], [segment()], [[0., -.05], [0., .05]])
    assert [l["sweep"]["blockers"] for l in report["layouts"]] == [[], ["post"], []]
    assert report["coverage"]["other_obstacles"] == ["middle", "post"]
    assert report["layouts"][2]["center"] == pytest.approx([.25, .05, .785])
    assert not report["relocation_verified"] and robot.scene() == original and not env.step_count
    with pytest.raises(ValueError, match="protect"):
        robot.preview_layouts(["west", "missing"], [segment()])
    with pytest.raises(ValueError, match="pickup"):
        robot.preview_layouts(["west", "east"], [segment(), segment()], last_n=1,
                              pickup=dict(name="east", xyz=[.32, 0., .79], held_span_mm=20))
    assert robot.scene() == original


def test_protect_and_payload_world_preserve_local_shape(setup):
    robot, env = setup
    parts = [dict(center=[x, 0., 0.], size=[.01, .08, .04]) for x in (-.045, .045)]
    robot.protect("slot", [.25, 0., .785], [.1, .08, .04], 0., yaw_deg=90, parts=parts)
    box = robot.scene()["obstacles"]["slot"]
    assert box["parts"] == parts and box["yaw_deg"] == 90
    graph = robot._ledger.memory.boxes["slot"]
    assert graph["shape"]["parts"] == parts and graph["size"] == pytest.approx([.08, .1, .04])
    robot.payload_world("left", **box)
    assert robot.scene()["payloads"]["left"]["parts"] == parts
    robot.payload("right", box["size"], parts=parts)
    assert robot.scene()["payloads"]["right"]["parts"] == parts
    parts.clear()
    assert len(robot.scene()["payloads"]["right"]["parts"]) == 2 and not env.step_count


def test_layout_is_read_only_and_matches_current_route(setup):
    robot, env = setup
    route = dict(name="work", segments=[segment()])
    original, scene = deepcopy(route), deepcopy(robot.scene())
    robot.preview_focus("base", "deliver")
    history = deepcopy(robot.preview_history())
    report = robot.preview_layouts("base", route, [[0., -.05]])
    assert report["passing_indices"] == [0, 1]
    assert report["coverage"] == dict(other_obstacles=[], payload_arms=[], fixed_segments=0)
    assert report["layouts"][1]["sweep"]["scope"] == "table edges only"
    assert "pickup exit" in report["advice"]
    assert not report["relocation_verified"]
    assert route == original and robot.scene() == scene and env.step_count == 0
    search = robot._ledger.preview_search
    assert search.checked == 2 and search.feasible_route is None
    assert robot.preview_history() == history
    assert report["layouts"][0]["route"] == robot.preview_routes([route])["routes"][0]
    assert search.feasible_route is not None
    assert report["layouts"][1]["head"]["px_per_cm"][0] > report["layouts"][0]["head"]["px_per_cm"][0]


@pytest.mark.parametrize("empty", [[], ()])
def test_empty_shifts_only_check_stationary_layout(setup, empty):
    robot, env = setup
    before = deepcopy(robot.scene())
    report = robot.preview_layouts("base", [segment()], shifts_xy=empty)
    base, = report["layouts"]
    assert base["shift_xy"] == [0., 0.] and report["passing_indices"] == [0]
    assert not report["relocation_verified"] and "No slide was tested" in report["advice"]
    assert robot._ledger.preview_search.checked == 1
    assert robot._ledger.preview_search.feasible_route is None
    assert robot.scene() == before and env.step_count == 0
    assert base == robot.preview_layouts("base", [segment()])["layouts"][0]


def test_shift_can_fix_reach_without_creating_a_live_route(setup):
    robot, env = setup
    robot.protect("base", [-.168, .052, .784], [.146, .126, .038], .003)
    route = [segment(-.165, .018, .83, pitch=90, yaw=95, roll=0, path="auto")]
    report = robot.preview_layouts("base", route, [[.15, -.1]])
    assert report["passing_indices"] == [1], report
    assert "out of reach" in report["layouts"][0]["route"]["reason"]
    assert robot._ledger.preview_search.feasible_route is None and env.step_count == 0
    assert not robot.preview_routes([route])["routes"][0]["feasible"]


def test_shifted_box_still_blocks_the_shifted_target_and_counts_as_collision(setup):
    robot, env = setup
    # Wider than the open fingers so neither pose can straddle the obstacle.
    robot.protect("base", [.25, 0., .95], [.10]*3, .002)
    search = robot._ledger.preview_search
    search.MAX_SAME_BLOCKER = 2
    report = robot.preview_layouts("base", [segment()], [[0., -.1]])
    assert report["passing_indices"] == []
    assert all(row["route"]["collision"]["obstacle"] == "base" for row in report["layouts"])
    assert not search.blockers and search.last_failure is None and env.step_count == 0
    with pytest.raises(PreviewSearchStopped):
        robot.preview_layouts("base", [segment()], [[0., -.1]])
    assert search.stopped["reason"] == "repeated_collision"
    assert "feasible_route" not in search.stopped


def test_padding_overlap_does_not_require_moving_an_already_reachable_support(setup):
    robot, _ = setup
    robot.protect("nearby", [.35, 0., .785], [.08, .08, .04], .01)
    report = robot.preview_layouts("base", [segment()], [[0., -.05]])
    assert report["passing_indices"] == [0]
    assert report["coverage"]["other_obstacles"] == ["nearby"]
    assert all(row["route"]["predicted_reached"] and row["sweep"]["blockers"] == ["nearby"]
               for row in report["layouts"])


def test_loaded_turn_guard_also_applies_to_shifted_scene(setup):
    robot, env = setup
    robot._supporting.update(("left", "right"))
    result = robot.preview_layouts("base", [segment(pitch=90, yaw=0)], [[0., -.05]])
    assert all("Both hands carry" in row["route"]["reason"] for row in result["layouts"])
    assert not result["passing_indices"] and env.step_count == 0


def test_layout_budget_is_shared_with_normal_previews(setup):
    robot, _ = setup
    search = robot._ledger.preview_search
    search.MAX_CANDIDATES = 3
    with pytest.raises(PreviewSearchStopped):
        robot.preview_layouts("base", [segment()])
    assert search.checked == 0 and search.stopped["reason"] == "candidate_limit"


def test_only_shift_selected_suffix_arm_and_its_world_contacts():
    grip = dict(contacts=[[.25, .01, .93], [.25, -.01, .93]], width_mm=21, error_mm=1)
    goal = segment(z=.93, pitch=90, grasp=grip)
    goal["left"] = dict(xyz=[-.2, .1, 1.], pitch=30)
    goal["contact"] = dict(arm="right", obstacle="base", body="gripper", start=.9)
    route = [segment(), goal, segment(z=1.)]
    original = deepcopy(route)
    with pytest.raises(ValueError, match="arm"):
        layout_routes(route, [[0., -.1]], 2, None)
    shifted, = layout_routes(route, [[.05, -.1]], 2, "right")
    assert route == original and shifted[0] == original[0]
    assert shifted[1]["left"] == goal["left"] and shifted[1]["contact"] == goal["contact"]
    assert shifted[1]["right"]["grasp"]["contacts"][0] == pytest.approx([.3, -.09, .93])
    assert shifted[1]["right"]["grasp"]["width_mm"] == 21
    assert shifted[2]["right"]["xyz"] == pytest.approx([.3, -.1, 1.])
    both, = layout_routes(route, [[.05, -.1]], 2, "both")
    assert both[1]["left"]["xyz"] == pytest.approx([-.15, 0., 1.])


def test_defaults_always_include_original_and_shared_nearer_work_area():
    assert layout_shifts([-.16, .05, .78], None) == [[0., 0.], [0., -.1], [.16, 0.], [.16, -.1]]
    assert len(layout_shifts([0., .05, .78], None)) == 4


@pytest.mark.parametrize("shifts", ["", {}, [[0, 0]], [[0, -.1]]*2, [[0, -.1, .2]], [[False, .1]],
                                    [[float("nan"), .2]], [[.1, float("inf")]], [[.1, 0]]*4, [{.1, 0}]])
def test_reject_invalid_shifts(shifts):
    with pytest.raises(ValueError):
        layout_shifts([0., .05, .78], shifts)


def test_missing_support_or_bad_target_fails_before_search(setup):
    robot, _ = setup
    with pytest.raises(ValueError, match="protect"):
        robot.preview_layouts("missing", [segment()])
    for opts in (dict(last_n=0), dict(last_n=True), dict(last_n=2), dict(arm="left"), dict(arm="other")):
        with pytest.raises(ValueError):
            robot.preview_layouts("base", [segment()], **opts)
    assert robot._ledger.preview_search.checked == 0


def test_approximate_miss_does_not_become_passing_layout():
    geometry = [dict(sweep=dict(clear=True))]*2
    report = layout_report("base", dict(layout_geometry=geometry, routes=[
        dict(feasible=True, predicted_reached=False), dict(feasible=False, predicted_reached=False)]),
        dict(obstacles={"base": {}}, payloads={}), 0)
    assert report["passing_indices"] == []
