"""Historical wrist sweeps only use delivered, uninterrupted placements."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from GCWM import geometry, outline_history
from GCWM.hosts import robodojo_sight
from GCWM.outline_stereo import estimate_height
from GCWM.outline_vision import _source

from .test_outline_stereo import _view
from .test_outline_vision import REGION, circles

HEAD, ARM, EXTRA = "cam_head", "cam_right_wrist", "cam_left_wrist"


def _render(wrist, head, z=0.8):
    """Draw two circles at a common height, keeping their fixed-camera marks."""
    rgb = np.zeros((*wrist.shape, 3), np.uint8)
    angles = np.linspace(0, 2 * np.pi, 128)
    for x in (-0.06, 0.06):
        points = np.column_stack(
            (x + 0.04 * np.sin(angles), 0.04 * np.cos(angles), np.full(angles.size, 0.8))
        )
        points = head.pos + (points - head.pos) * ((z - head.pos[2]) / (0.8 - head.pos[2]))
        rc = geometry.project(wrist, points)
        cv2.fillPoly(rgb, [np.rint(rc[:, ::-1]).astype(np.int32)], (200, 200, 200))
    return rgb


def _motion(**kwargs):
    return SimpleNamespace(
        stateful=True,
        tool="move_both",
        ok=True,
        env_steps=3,
        kwargs=kwargs,
        summary={"step": 2, "reached": True},
    )


def _setup():
    robot, specs, ids = circles()
    head = robot._view(HEAD, 0)
    wrist = _view((0.16, 0.22, 1.17))
    archive = SimpleNamespace(
        views={(HEAD, 2): head, (HEAD, 1): head, (ARM, 2): wrist, (ARM, 1): wrist},
        frames={
            (HEAD, 2): robot.frame,
            (HEAD, 1): robot.frame.copy(),
            (ARM, 2): np.zeros_like(robot.frame),
            (ARM, 1): _render(wrist, head),
        },
        delivered={1: {HEAD, ARM}},
        records={1: {"state": {}}},
        reads=[],
    )
    archive.delivered_endpoint_cameras = lambda s: archive.delivered.get(s, set())

    def read(camera, *, step):
        archive.reads.append((camera, step))
        return archive.frames[camera, step]

    robot.CAMERAS = HEAD, ARM, EXTRA
    robot.now = robot._ledger.memory.step = 2
    robot._ledger.records = [_motion()]
    robot._backend = SimpleNamespace(_capture=archive)
    robot._view = lambda camera, step: archive.views[camera, step]
    robot.image = read
    return robot, archive, specs, ids


def _fit(robot, spec, *, images=None, eps=2):
    cache = {} if images is None else images
    source = _source(robot, 2, spec, HEAD, eps, cache, None)
    return estimate_height(robot, 2, source, cache, pixel_error_px=eps)


def test_stable_boundary_uses_real_delivered_history_once_per_batch():
    robot, archive, specs, ids = _setup()
    query = dict(outlines=specs)
    rows = robot.measure_candidates([query] * 4, step=2)
    assert archive.reads.count((HEAD, 1)) == archive.reads.count((ARM, 1)) == 1
    assert all(r["advisory"] and r["evidence_id"] is None for r in rows)
    for label, oid in zip("AB", ids, strict=True):
        fit = rows[0]["second_view"]["heights"][label]
        assert fit["source"] == "historical_wrist" and fit["prior_head"] == "stable"
        assert fit["step"] == 1 and fit["camera"] == ARM
        assert fit["z"] == pytest.approx(0.8, abs=0.004)
        fact = robot.memory(oid)["facts"]["outline/" + oid]
        assert fact["step"] == 2 and fact["wrist_step"] == 1


def test_live_estimate_takes_priority_with_no_archive_reads():
    robot, archive, specs, _ = _setup()
    before = _fit(robot, specs[0])
    archive.reads.clear()
    archive.frames[ARM, 2] = archive.frames[ARM, 1]
    now = _fit(robot, specs[0])
    assert now["z_error_mm"] < before["z_error_mm"]
    assert now.get("source") != "historical_wrist"
    assert all(step == 2 for _, step in archive.reads)


def test_history_cannot_arbitrate_between_disagreeing_live_cameras():
    robot, archive, specs, _ = _setup()
    archive.frames[ARM, 2] = archive.frames[ARM, 1]
    view = archive.views[EXTRA, 2] = _view((-0.2, 0.2, 1.17))
    archive.frames[EXTRA, 2] = _render(view, archive.views[HEAD, 2], z=0.767)
    assert _fit(robot, specs[0]) is None
    assert all(step == 2 for _, step in archive.reads)
    # The third camera really does support a different height.
    archive.frames[ARM, 2] = np.zeros_like(robot.frame)
    assert _fit(robot, specs[0])["z"] == pytest.approx(0.767, abs=0.004)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "undelivered",
        "prior_head_missing",
        "shift",
        "occluded",
        "contact",
        "held",
        "collision",
        "graph_change",
        "unknown_motion",
        "new_proxy",
    ],
)
def test_unsafe_history_has_no_estimate_or_new_approval(change):
    robot, archive, specs, ids = _setup()
    memory = robot._ledger.memory
    if change == "missing":
        del archive.frames[ARM, 1]
    elif change == "undelivered":
        archive.delivered[1] = {HEAD}
    elif change == "prior_head_missing":
        archive.delivered[1] = {ARM}
    elif change == "shift":
        archive.frames[HEAD, 1] = np.roll(robot.frame, 6, axis=1)
    elif change == "occluded":
        archive.frames[HEAD, 1].fill(0)
    elif change == "contact":
        robot._ledger.records = [_motion(contact={"obstacle": "one"})]
    elif change == "held":
        memory._holds["left"] = {"entity": ids[0]}
    elif change == "collision":
        robot._ledger.records[0].summary["collision"] = {"obstacle": "one"}
    elif change == "graph_change":
        memory.observe("one", evidence=HEAD, changed=True)
    elif change == "unknown_motion":
        robot._ledger.records[0].summary.clear()
    else:
        args = dict(op="protect", name=ids[0], **memory.boxes[ids[0]])
        memory._scene(SimpleNamespace(kwargs=args, summary={}, index=10))
    assert _fit(robot, specs[0]) is None
    if change in ("undelivered", "prior_head_missing", "shift", "occluded", "contact"):
        assert (ARM, 1) not in archive.reads
    assert "outline/" + ids[0] not in memory._facts


def test_unrelated_contact_does_not_cancel_the_static_object():
    robot, archive, specs, _ = _setup()
    robot._ledger.records = [_motion(contact={"obstacle": "two"})]
    assert _fit(robot, specs[0])["step"] == 1
    assert _fit(robot, specs[1]) is None


def test_occlusion_requires_recent_clear_motion_and_never_creates_a_graph_fact(monkeypatch):
    robot, archive, specs, ids = _setup()
    stable = _fit(robot, specs[0])
    archive.frames[HEAD, 1].fill(0)
    mask = np.ones(robot.frame.shape[:2], dtype=bool)
    monkeypatch.setattr(robodojo_sight, "robot_pixels", lambda *args, **kw: mask)
    query = dict(outlines=[specs[0], dict(xy=REGION)])
    (row,) = robot.measure_candidates([query], step=2)
    fit = row["second_view"]["heights"]["A"]
    assert fit["prior_head"] == "arm_occlusion" and fit["step"] == 1
    assert fit["z_error_mm"] > stable["z_error_mm"]
    assert "outline/" + ids[0] not in robot.memory(ids[0])["facts"]
    archive.delivered[0] = archive.delivered.pop(1)
    for name in (ARM, HEAD):
        archive.frames[name, 0] = archive.frames[name, 1]
        archive.views[name, 0] = archive.views[name, 1]
    archive.records[0] = archive.records[1]
    assert _fit(robot, specs[0]) is None


def test_camera_and_error_budget_cannot_collide_in_the_historical_cache(monkeypatch):
    robot, archive, specs, _ = _setup()
    cache, calls = {}, []
    match = outline_history._match

    def count(*args, **kw):
        calls.append(args[-1])
        return match(*args, **kw)

    monkeypatch.setattr(outline_history, "_match", count)
    estimate = _fit(robot, specs[0], images=cache)
    assert _fit(robot, specs[0], images=cache) == estimate and calls == [2.0]
    assert _fit(robot, specs[0], images=cache, eps=3)["z_error_mm"] > estimate["z_error_mm"]
    assert calls == [2.0, 3.0]
    # Reuse the same marks and even the same calibration under another name.
    archive.views[EXTRA, 2] = archive.views[HEAD, 2]
    archive.frames[EXTRA, 2] = robot.frame.copy()
    assert _fit(robot, dict(specs[0], camera=EXTRA), images=cache) is None
