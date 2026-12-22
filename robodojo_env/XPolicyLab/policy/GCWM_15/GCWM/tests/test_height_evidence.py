"""These observations may add a comparison but never change real collision geometry."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM import geometry
from GCWM.height_evidence import compare_height_scene
from GCWM.hosts.robodojo_sight import View, intrinsic_matrix

from .test_scene_memory import call, measure
from .test_scene_memory import robot as rig_robot  # noqa: F401


@pytest.fixture
def rig(rig_robot, monkeypatch):  # noqa: F811
    robot = rig_robot
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot._ledger.memory.declare(["body", "other"])
    robot._ledger.set_context(cell=1)
    views = {}
    for name, x in [("cam_head", -0.20), ("cam_left_wrist", 0.20)]:
        pose = np.eye(4)
        pose[:3, 3] = [x, 0, 1.5]
        views[name] = View(intrinsic_matrix(450.0), pose)
    monkeypatch.setattr(robot, "_view", lambda camera, step: views[camera])
    return robot, robot._ledger.memory, views


def register(robot, name="O1", **kw):
    robot.protect(name, [0.0, 0.0, 0.80], [0.12, 0.08, 0.04], margin=0.001, **kw)


def marks(rig, points=None, *, steps=(0, 0), single=False):
    robot, _, views = rig
    if points is None:
        points = [[x, y, 0.86] for x in (-0.06, 0.06) for y in (-0.04, 0.04)]
    obs = [
        (name, geometry.project(v, points), s)
        for (name, v), s in zip(views.items(), steps, strict=True)
    ]
    if single:
        for i in range(len(points)):
            robot.triangulate([(name, rc[i], s) for name, rc, s in obs])
    else:
        return robot.triangulate(obs)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_measured_boundary_compares_before_or_after_registration(rig, first, single):
    bot, mem, _ = rig
    if first:
        register(bot)
    marks(rig, single=single)
    if not first:
        register(bot)
    scene = bot.scene()
    baseline = deepcopy(scene)
    version = mem.version
    shadows, notes = compare_height_scene(mem, scene)
    assert len(notes) == 1 and notes[0]["points"] == 4
    assert notes[0]["observed_top_m"] == pytest.approx(0.86)
    assert notes[0]["registered_top_m"] == pytest.approx(0.82)
    assert shadows["obstacles"]["O1"]["center"] == pytest.approx([0.0, 0.0, 0.82])
    assert shadows["obstacles"]["O1"]["size"] == pytest.approx([0.12, 0.08, 0.08])
    shadows["obstacles"]["O1"]["center"][0] = 999
    assert bot.scene() == scene == baseline and mem.version == version and not mem.guards
    assert bot._backend.env_steps() == 0


def test_early_height_advice_is_one_off_and_survives_unrelated_motion(rig):
    bot, mem, _ = rig
    register(bot)
    call(
        bot._ledger,
        "move_pose",
        dict(arm="right", xyz=[0.30, 0.20, 0.9]),
        dict(step=1, reached=True),
        n=7,
    )
    marks(rig)
    notes = mem.notice()["updates"]
    assert any(
        isinstance(s, dict) and s.get("points") == 4 and s["proxy_xy"] == [0.0, 0.0] for s in notes
    )
    bot._ledger.set_context(cell=2)
    register(bot)
    assert compare_height_scene(mem, bot.scene())[0]
    assert not mem.notice()
    bot.unprotect("O1")
    register(bot)
    assert compare_height_scene(mem, bot.scene())[0]
    assert not mem.notice()
    mem.observe("O1", changed=True, evidence="cam_head")
    marks(rig)
    assert compare_height_scene(mem, bot.scene()) == (None, [])
    marks(rig, steps=(1, 1))
    assert compare_height_scene(mem, bot.scene())[0]


@pytest.mark.parametrize(
    "props",
    [
        {"views": 1},
        {"height_guess": True},
        {"geometry_error": True},
        {"found": False},
        {"top_z": 0.81},
        {"x": 0.07},
        {"length_m": 0.32},
    ],
)
def test_unusable_localizations_do_not_suggest_a_solid(rig, props):
    bot, mem, _ = rig
    register(bot)
    data = dict(top_z=0.86, height_m=0.08, center_xyz=[0.0, 0.0, 0.82])
    if "x" in props:
        data["center_xyz"][0] = props["x"]
    measure(bot._ledger, "O1", **(data | props))
    assert compare_height_scene(mem, bot.scene()) == (None, [])


def test_locate_extends_existing_center_warning_without_overwriting_geometry(rig):
    bot, mem, _ = rig
    measure(bot._ledger, "body", center_xyz=[0.008, 0.0, 0.82], height_m=0.08, top_z=0.86)
    register(bot)
    notices = mem.notice()["updates"]
    (warn,) = [n for n in notices if isinstance(n, dict) and n.get("entity") == "O1"]
    assert warn["proxy_center"] == [0.0, 0.0, 0.8] and warn["center_xyz"] == [0.008, 0.0, 0.82]
    assert warn["observed_top_m"] == 0.86 and warn["views"] == 2
    assert compare_height_scene(mem, bot.scene())[0]
    bot._ledger.set_context(cell=2)
    call(
        bot._ledger,
        "move_pose",
        dict(
            arm="left",
            xyz=[0.0, 0.0, 0.84],
            contact=dict(arm="left", body="gripper", obstacle="O1", start=0.4),
        ),
        dict(step=1, reached=True),
        n=2,
    )
    assert compare_height_scene(mem, bot.scene()) == (None, [])


@pytest.mark.parametrize(
    "kind",
    ["duplicate", "line", "mixed", "lower", "two", "overlap", "projected", "conflict", "composite"],
)
def test_weak_or_ambiguous_points_are_not_an_object_boundary(rig, kind):
    bot, mem, views = rig
    register(
        bot,
        **(
            dict(parts=[dict(center=[0.0, 0.0, 0.0], size=[0.08, 0.06, 0.02])])
            if kind == "composite"
            else {}
        ),
    )
    points = [[x, y, 0.86] for x in (-0.06, 0.06) for y in (-0.04, 0.04)]
    if kind == "duplicate":
        points = [points[0], points[3]] * 4
    if kind == "line":
        points = [[x, -0.04, 0.86] for x in (-0.06, -0.03, 0.03, 0.06)]
    if kind == "lower":
        points = [[x, y, 0.807] for x, y, _ in points]
    if kind == "two":
        points = points[:2]
    if kind == "overlap":
        register(bot, "O2")
    if kind == "projected":
        bot.project(points, "cam_head", step=0)
    if kind == "conflict":
        points[-1][2] = 0.94
    if kind == "mixed":
        mem.step = 1
    marks(rig, points, steps=(0, int(kind == "mixed")))
    assert compare_height_scene(mem, bot.scene()) == (None, [])


def test_rotated_boundary_keeps_source_axes_and_ignores_hypothetical_scene(rig):
    bot, mem, _ = rig
    register(bot, yaw_deg=53)
    c, s = np.cos(np.radians(53)), np.sin(np.radians(53))
    points = [[x * c - y * s, x * s + y * c, 0.86] for x in (-0.06, 0.06) for y in (-0.04, 0.04)]
    marks(rig, points)
    scene = bot.scene()
    alt, _ = compare_height_scene(mem, scene)
    assert alt["obstacles"]["O1"]["yaw_deg"] == 53
    scene["obstacles"]["O1"]["center"][0] += 0.03
    assert compare_height_scene(mem, scene) == (None, [])


def test_hidden_disagreement_survives_reply_limit_once(rig):
    bot, mem, _ = rig
    register(bot)
    marks(rig)
    for i in range(3):
        mem._notices[i] = {"status": "contradicted", "id": i}
    assert all(s["status"] == "contradicted" for s in mem.notice()["updates"])
    bot._ledger.set_context(cell=2)
    assert mem.notice()["updates"][0]["registered_top_m"] == pytest.approx(0.82)
    bot._ledger.set_context(cell=3)
    assert not mem.notice()


def test_disagreeing_height_sources_do_not_select_the_taller_one(rig):
    bot, mem, _ = rig
    register(bot)
    measure(bot._ledger, "body", center_xyz=[0.0, 0.0, 0.84], height_m=0.12, top_z=0.9)
    assert compare_height_scene(mem, bot.scene())[0]
    marks(rig)
    assert compare_height_scene(mem, bot.scene()) == (None, [])


def test_newer_rim_can_supersede_the_old_locate_and_end_the_warning(rig):
    bot, mem, _ = rig
    register(bot)
    measure(bot._ledger, "body", center_xyz=[0.0, 0.0, 0.82], height_m=0.08, top_z=0.86)
    assert compare_height_scene(mem, bot.scene())[0]
    mem.step = 1
    marks(rig, [[x, y, 0.82] for x in (-0.06, 0.06) for y in (-0.04, 0.04)], steps=(1, 1))
    assert compare_height_scene(mem, bot.scene()) == (None, [])


def test_fresh_triangulation_only_does_not_modify_non_lite_scene(rig):
    bot, mem, _ = rig
    bot._lite_mode = mem.lite_mode = False
    register(bot)
    fit = marks(rig)
    assert np.all(fit["consistent"])
    assert compare_height_scene(mem, bot.scene()) == (None, [])
    assert not mem.height_evidence._marks
