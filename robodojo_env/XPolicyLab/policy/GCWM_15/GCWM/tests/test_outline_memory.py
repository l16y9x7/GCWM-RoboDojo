"""End-to-end object binding and reuse through Lite's public RGB calls."""

import json
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from GCWM import geometry, outline_observer, outline_stereo

from .test_outline_stereo import _view
from .test_outline_vision import circles


def _measure(camera, *pairs):
    return camera.measure_candidates(
        [dict(outlines=p, limits_mm=[20, 60]) for p in pairs], step=camera.now
    )


def _fact(camera, oid, **options):
    return camera.memory(oid, **options)["facts"].get("outline/" + oid)


def _at_id(spec, oid, **options):
    return dict(roi=spec["roi"], shape="circle", object_id=oid, **options)


def _protect(memory, oid, **fields):
    box = dict(memory.boxes[oid], **fields)
    record = dict(op="protect", name=oid, **box)
    memory._scene(SimpleNamespace(kwargs=record, summary={}, index=10))


def _stereo(monkeypatch, z=0.804):
    def estimate(robot, step, source, images, **kwargs):
        if z is None:
            return None
        height = z(source) if callable(z) else z
        return dict(camera="cam_left_wrist", z=height, z_error_mm=2.0, coverage=0.95)

    monkeypatch.setattr(outline_stereo, "estimate_height", estimate)


def test_rendered_wrist_estimates_persist_and_read_back_without_authorizing_motion():
    camera, specs, ids = circles()
    memory = camera._ledger.memory
    before = memory.version
    proxies = deepcopy(memory.boxes)
    head = camera._view("cam_head", 0)
    wrist = _view((0.16, 0.22, 1.17))
    camera.CAMERAS = ("cam_head", "cam_right_wrist")
    image = np.zeros_like(camera.frame)
    angles = np.linspace(0, 2 * np.pi, 128)
    for x in (-0.06, 0.06):
        xyz = np.column_stack(
            (x + 0.04 * np.sin(angles), 0.04 * np.cos(angles), np.full(len(angles), 0.8))
        )
        rc = geometry.project(wrist, xyz)
        cv2.fillPoly(image, [np.rint(rc[:, ::-1]).astype(np.int32)], (200, 200, 200))
    camera.image = lambda cam, *, step: camera.frame if cam == "cam_head" else image
    camera._view = lambda cam, step: head if cam == "cam_head" else wrist
    camera._grasp_checks = {"left": (0, "untouched")}
    camera._contact_evidence = {}
    original = deepcopy(specs)
    (row,) = _measure(camera, specs)
    assert row["advisory"] and row["evidence_id"] is None
    assert row["second_view"]["heights"]["A"]["camera"] == "cam_right_wrist"
    assert row["graph_check"]["heights"]["A"]["source"] == "proxy_estimate"
    assert "unknown" in row["graph_check"]["assumption"]
    assert _fact(camera, ids[0], snapshot_id=before) is None
    assert specs == original
    for oid in ids:
        measured = _fact(camera, oid)
        assert measured["cameras"] == ["cam_head", "cam_right_wrist"]
        assert measured["step"] == 0 and measured["pose_current"]
        assert measured["z"] == pytest.approx(0.8, abs=0.004)
        assert measured["dimensions"]["radius_mm"] == pytest.approx(40, abs=3)
        assert "height_mm" not in measured["dimensions"]

    # A later frame loses the second view. Names and IDs should both resolve.
    image.fill(0)
    camera.now = memory.step = 1
    pair = [_at_id(specs[0], "one"), _at_id(specs[1], ids[1])]
    (reused,) = _measure(camera, pair)
    assert "second_view" not in reused
    for source, oid in zip(reused["sources"], ids, strict=True):
        assert source["object_id"] == oid and source["z_source"] == "stereo_history"
        assert source["z_error_mm"] == _fact(camera, oid)["z_error_mm"] > 0
    assert reused["graph_check"]["heights"]["A"]["step"] == 0
    assert reused["evidence_id"] is None and reused["advisory"]
    assert memory.boxes == proxies and not memory.guards and not memory._holds
    assert camera._grasp_checks == {"left": (0, "untouched")} and not camera._contact_evidence
    json.dumps(reused, allow_nan=False)


def test_one_option_per_batch_and_no_learning_between_candidates(monkeypatch):
    camera, pair, ids = circles()
    _stereo(monkeypatch)
    calls = []

    def suggest(robot, targets):
        calls.append((robot, targets))
        return {"camera": "cam_right_wrist"}

    monkeypatch.setattr(outline_observer, "suggest_observer", suggest)
    query = dict(outlines=pair, limits_mm=[38, 39])
    rows = camera.measure_candidates([query, query], step=0)
    assert len(calls) == 1 and calls[0][0] is camera
    assert [target[0] for target in calls[0][1]] == ["A", "B"]
    assert sum("observer_option" in row for row in rows) == 1
    assert all(row["graph_check"]["heights"]["A"]["source"] == "proxy_estimate" for row in rows)
    assert all(_fact(camera, oid) for oid in ids)


@pytest.mark.parametrize("problem", ["held", "stale", "guarded", "shift", "ambiguous", "offset"])
def test_uncertain_identity_does_not_poison_the_other_outline(monkeypatch, problem):
    camera, pair, (a, b) = circles()
    memory = camera._ledger.memory
    _stereo(monkeypatch)
    if problem == "held":
        memory._holds["left"] = {"entity": a}
    elif problem == "stale":
        memory.observe(a, evidence="cam_head", changed=True)
    elif problem == "guarded":
        memory.guards[a] = deepcopy(memory.boxes[a])
    elif problem == "shift":
        _protect(memory, a, center=[-0.18, 0.0, 0.79])
    elif problem == "ambiguous":
        third = memory.declare(["third"])["third"]
        memory._scene(
            SimpleNamespace(
                kwargs=dict(op="protect", name=third, **memory.boxes[a]), summary={}, index=10
            )
        )
    else:
        memory.boxes[a]["recheck_offset"] = [0.02, 0, 0]
    (row,) = _measure(camera, pair)
    assert row["status"] == "conditional" and _fact(camera, a) is None
    assert "object_id" not in row["sources"][0] and _fact(camera, b)["pose_current"]
    assert set(row["graph_check"]["heights"]) == {"B"}


def test_explicit_id_never_replaces_observed_identity_or_user_supplied_plane(monkeypatch):
    camera, specs, (a, b) = circles()
    _stereo(monkeypatch)
    _measure(camera, specs)
    _stereo(monkeypatch, None)
    swapped = [_at_id(specs[0], b), _at_id(specs[1], a)]
    unknown = [_at_id(specs[0], "undeclared"), specs[1]]
    manual = [dict(specs[0], object_id=a, z=0.799), specs[1]]
    wrong, bad, explicit = _measure(camera, swapped, unknown, manual)
    assert wrong["status"] == "unknown"
    assert bad["status"] == "unknown"
    assert explicit["sources"][0]["z"] == 0.799
    assert explicit["graph_check"]["heights"]["A"]["z"] == 0.804
    assert _fact(camera, a)["z"] == _fact(camera, b)["z"] == 0.804


def test_only_real_base_evidence_transfers_height_after_a_move(monkeypatch):
    camera, specs, (a, b) = circles()
    memory = camera._ledger.memory
    _stereo(monkeypatch)
    with_base = [dict(specs[0], base_z=0.78, base_error_mm=1), dict(specs[1], base_z=0.78)]
    _measure(camera, with_base)
    dims = _fact(camera, a)["dimensions"]
    assert dims["height_mm"] == 24 and dims["height_error_mm"] == 3
    assert "height_mm" not in _fact(camera, b)["dimensions"]

    # New stereo evidence of the same face need not include a second base reading.
    camera.now = memory.step = 1
    _measure(camera, specs)
    updated = _fact(camera, a)
    assert updated["dimensions"]["height_mm"] == 24
    assert updated["dimensions"].get("height_step", updated["step"]) == 0
    memory.observe(a, evidence="cam_head", changed=True)
    stale = _fact(camera, a)
    assert not stale["pose_current"] and "z" not in stale
    assert _fact(camera, b)["pose_current"]
    _stereo(monkeypatch, None)
    (row,) = _measure(camera, specs)
    assert "A" not in row["graph_check"]["heights"]
    _protect(memory, a, center=[-0.06, 0, 0.794])
    changed, anchored = _measure(
        camera, specs, [_at_id(specs[0], a, base_z=0.782, base_error_mm=2), specs[1]]
    )
    assert changed["graph_check"]["heights"]["A"]["source"] == "proxy_estimate"
    assert anchored["sources"][0]["z_source"] == "relative_to_base"
    assert anchored["sources"][0]["z"] == 0.806
    assert anchored["sources"][0]["z_error_mm"] == 5
    assert anchored["graph_check"]["heights"]["A"]["step"] == 0
    assert not _fact(camera, a)["pose_current"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("case", ["absent", "compatible", "contradiction"])
def test_base_hypotheses_resolve_per_dimension_independent_of_order(monkeypatch, reverse, case):
    camera, specs, (a, b) = circles()
    _stereo(monkeypatch)
    base = dict(specs[0], base_z=0.780, base_error_mm=1)
    other = {
        "absent": specs[0],
        "compatible": dict(specs[0], base_z=0.781, base_error_mm=2),
        "contradiction": dict(specs[0], base_z=0.790, base_error_mm=1),
    }[case]
    pair = [[base, specs[1]], [other, specs[1]]]
    _measure(camera, *(reversed(pair) if reverse else pair))
    current = _fact(camera, a)
    dims = current["dimensions"]
    assert current["pose_current"] and current["z"] == 0.804
    assert dims["radius_mm"] == pytest.approx(40, abs=3)
    assert "height_mm" not in _fact(camera, b)["dimensions"]
    if case == "contradiction":
        assert not {"height_mm", "height_error_mm", "height_step"}.intersection(dims)
    else:
        assert dims["height_mm"] == 24 and dims["height_error_mm"] == 3
        assert dims.get("height_step", current["step"]) == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_conflicting_planes_quarantine_one_object_until_a_new_frame(monkeypatch, reverse):
    camera, specs, (a, b) = circles()

    def height(source):
        if source[2]["center_xy_m"][0] < 0:
            return 0.794 if source[2]["z"] < 0.8 else 0.806
        return 0.8

    _stereo(monkeypatch, height)
    candidates = [specs, [dict(specs[0], z=0.799), specs[1]]]
    _measure(camera, *(reversed(candidates) if reverse else candidates))
    assert _fact(camera, a)["status"] == "needs_review"
    assert _fact(camera, b)["pose_current"]
    _measure(camera, specs)
    assert _fact(camera, a)["status"] == "needs_review"
    camera.now = camera._ledger.memory.step = 1
    (fresh,) = _measure(camera, specs)
    assert "A" not in fresh["graph_check"]["heights"]
    assert _fact(camera, a)["z"] == 0.806
    assert _fact(camera, a)["pose_current"]


def test_no_stereo_does_not_promote_proxy_dimensions(monkeypatch):
    camera, specs, ids = circles()
    _stereo(monkeypatch, None)
    before = camera._ledger.memory.version
    (row,) = _measure(camera, specs)
    assert row["graph_check"]["heights"]["A"]["source"] == "proxy_estimate"
    assert all(_fact(camera, oid) is None for oid in ids)
    assert camera._ledger.memory.version == before


def test_missing_destination_keeps_reusable_source_without_inventing_inside(monkeypatch):
    camera, pair, (a, b) = circles()
    _stereo(monkeypatch)
    query = dict(outlines=[pair[0]])
    (first,) = camera.measure_candidates([query], step=0)
    assert first["status"] == "unknown" and "containment" not in first
    assert _fact(camera, a)["z"] == 0.804 and _fact(camera, b) is None
    _stereo(monkeypatch, None)
    camera.now = camera._ledger.memory.step = 1
    (second,) = camera.measure_candidates([dict(outlines=[_at_id(pair[0], a)])], step=1)
    assert second["status"] == "unknown" and "containment" not in second
    assert second["sources"][0]["z_source"] == "stereo_history"
    assert second["sources"][0]["z"] == 0.804


def test_duplicate_subject_does_not_write_or_count_two_estimates(monkeypatch):
    camera, specs, ids = circles()
    _stereo(monkeypatch)
    (row,) = _measure(camera, [specs[0]] * 2)
    assert "graph_check" not in row
    assert all(_fact(camera, oid) is None for oid in ids)


def test_changed_registration_never_reuses_old_world_height(monkeypatch):
    camera, specs, (a, b) = circles()
    _stereo(monkeypatch)
    _measure(camera, specs)
    _protect(camera._ledger.memory, a, center=[-0.06, 0, 0.809])
    _stereo(monkeypatch, None)
    (row,) = _measure(camera, specs)
    heights = row["graph_check"]["heights"]
    assert heights["A"]["source"] == "proxy_estimate"
    assert heights["A"]["z"] == 0.819
    assert heights["B"]["source"] == "stereo_history" and heights["B"]["entity"] == b
    assert not _fact(camera, a)["pose_current"]
    _protect(camera._ledger.memory, a, center=[-0.06, 0, 0.79])
    (restored,) = _measure(camera, specs)
    assert restored["graph_check"]["heights"]["A"]["source"] == "proxy_estimate"
