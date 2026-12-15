"""Only delivered observations can add visual reports to the active graph."""

from copy import deepcopy

import pytest

from .test_scene_memory import robot as _robot
from .test_scene_memory import sight

robot = _robot


@pytest.fixture
def scene(robot):
    robot.objects(["cover", "base"], aliases={"cap": "O1"})
    robot._ledger.memory.sync_plan(
        dict(
            next_id=1,
            milestones=[dict(id=1, target="fit", status="active", refs=[("O1", "on", "O2")])],
        )
    )
    return robot


def deliver(scene, camera="cam_head"):
    frames = scene._backend.toolkit.state
    frames.on_delivery([dict(step=frames.index(-1), images=[camera])])()


def test_observe_requires_delivered_current_camera(scene):
    deliver(scene)
    before = deepcopy(scene._ledger.memory.archive())
    with pytest.raises(ValueError):
        scene.observe("cover", evidence="cam_left_wrist", orientation="upright")
    assert scene._ledger.memory.archive() == before
    deliver(scene, "cam_left_wrist")
    assert scene.observe("cover", evidence="cam_left_wrist", orientation="upright")["object_id"] == "O1"


def test_observe_rejects_stale_frame_even_after_new_delivery(scene):
    deliver(scene)
    scene.wait(1)
    before = scene._ledger.memory.version
    with pytest.raises(ValueError):
        scene.observe("O2", evidence="cam_head", orientation="upright")
    deliver(scene)
    with pytest.raises(ValueError):
        scene.observe("O2", evidence="cam_head", orientation="upright", step=0)
    assert scene._ledger.memory.version == before
    assert scene.observe("O2", evidence="cam_head", orientation="upright", step=1)["object_id"] == "O2"


def test_observe_invalid_update_is_atomic(scene):
    deliver(scene)
    before = deepcopy(scene._ledger.memory.archive())
    for name, args in [
        ("unknown", dict(orientation="flat")),
        ("cover", {}),
        ("cap", dict(orientation="flat", relation=("on", "missing"))),
        ("cap", dict(relation=("on",))),
        ("cap", dict(relation=("", "base"))),
        ("cover", dict(visibility="unsupported")),
    ]:
        with pytest.raises(ValueError):
            scene.observe(name, evidence="cam_head", **args)
        assert scene._ledger.memory.archive() == before


@pytest.mark.parametrize("uncertain", [True, False])
def test_observe_relation_uses_existing_ids(scene, uncertain):
    deliver(scene)
    before = scene.memory("O1")
    scene._precision_release_arms.add("left")
    checks = scene._release_check_summary()
    out = scene.observe("cap", evidence="cam_head", relation=("on", "base"), uncertain=uncertain)
    key = "visual/O1/relation"
    assert out["object_id"] == "O1"
    assert out["snapshot_id"] == scene.memory("cover")["snapshot_id"]
    assert scene.objects() == {"cover": "O1", "base": "O2"}
    fact = scene.memory("cover")["facts"][key]
    assert fact == scene.memory("O2")["facts"][key]
    assert (fact["entity"], fact["value"], fact["other"]) == ("O1", "on", "O2")
    assert fact["status"] == ("uncertain" if uncertain else "reported")
    assert scene.memory("O1", snapshot_id=before["snapshot_id"]) == before
    assert scene.memory("O1")["facts"]["goal/M1"] == before["facts"]["goal/M1"]
    assert scene._release_check_summary() == checks
    assert not scene._contact_evidence
    assert scene._backend.env_steps() == 0


def test_observe_conflict_preserves_existing_collision_guard(scene):
    deliver(scene)
    scene.protect("cover", [0.0, 0.1, 0.8], [0.12, 0.08, 0.05], 0.002)
    scene._backend.toolkit._tools["locate"] = lambda **kwargs: sight(0.08)
    scene.locate("cover")
    guard = deepcopy(scene._ledger.memory.guards["cover"])
    first = scene.observe("O1", evidence="cam_head", orientation="face_up")
    assert scene.memory("cap")["facts"]["position/O1"]["status"] == "measured"
    scene.observe("cap", evidence="cam_head", orientation="face_down")
    current = scene.memory("cover")["facts"]
    assert current["position/O1"]["status"] == "needs_review"
    assert scene._ledger.memory.guards["cover"] == guard
    old = scene.memory("cover", snapshot_id=first["snapshot_id"])["facts"]
    assert old["position/O1"]["status"] == "measured"
    assert current["guard/cover"] == old["guard/cover"]


def test_observe_visibility_alone_does_not_erase_geometry(scene):
    deliver(scene)
    scene._backend.toolkit._tools["locate"] = lambda **kwargs: sight()
    scene.locate("base")
    measured = scene.memory("base")["facts"]["position/O2"]
    scene.observe("base", evidence="cam_head", visibility="partial")
    assert scene.memory("base")["facts"]["position/O2"] == measured
