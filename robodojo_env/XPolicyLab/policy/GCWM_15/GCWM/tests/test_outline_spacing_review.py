"""Intervals clarify voluntary spacing checks without changing execution."""
import json

import pytest

from GCWM import outline_observer, outline_stereo
from GCWM.outline_vision import _spacing_review

from .test_outline_vision import BLOCK, Camera, circles, face


def test_explicit_spacing_range_reports_limits_without_overriding_geometry():
    c = Camera()
    pair = [face(c, BLOCK), face(c, BLOCK + [0.09, 0])]
    q = dict(outlines=pair, axis=[1, 0])
    raw, fits, close, far, reverse = c.measure_candidates([
        q, dict(q, limits_mm=[5, 75]), dict(q, limits_mm=[None, 41]),
        dict(q, limits_mm=[65, None]), dict(q, axis=[-1, 0], limits_mm=[-160, -100])
    ], step=0)
    assert "spacing_review" not in raw
    assert [r["spacing"] for r in (fits, close, far, reverse)] == [
        "within", "borderline", "outside", "within"]
    assert [r["spacing_review"]["status"] for r in (fits, close, far, reverse)] == [
        "within", "uncertain", "outside", "within"]
    assert close["spacing_review"]["required_mm"] == [None, 41]
    assert close["spacing_review"]["estimated_mm"] == pytest.approx([
        40 - close["axis_error_mm"], 40 + close["axis_error_mm"]])
    assert "possibly above maximum" in close["spacing_review"]["unresolved"]
    assert reverse["spacing_review"]["estimated_mm"][1] < 0
    assert all(row["evidence_id"] is None and row["advisory"] for row in (fits, close, far))
    json.dumps([fits, close, far, reverse], allow_nan=False)


def test_disjoint_opposite_hypotheses_do_not_become_one_definite_miss():
    r = dict(spacing="outside", edge_gap_mm=12, error_mm=3,
             graph_check=dict(spacing="outside", edge_gap_mm=78, error_mm=4),
             second_view=dict(spacing="borderline", edge_gap_mm=22, error_mm=10,
                              heights={"A": dict(z=0.8)}),
             sources=[dict(camera="cam_head"), dict(camera="cam_left_wrist")])
    review = _spacing_review(r, [20, 48])
    assert review["status"] == "uncertain" and review["estimated_mm"] == [9, 82]
    assert "unverified height B" in review["unresolved"]
    assert _spacing_review(dict(r, second_view=r["graph_check"]), [20, 48])["status"] == "uncertain"
    assert _spacing_review(dict(r, spacing="within", edge_gap_mm=27), [20, 48])["status"] == "uncertain"


def test_observer_explains_gap_and_scene_keeps_historical_provenance(monkeypatch):
    c, pair, ids = circles()
    c.now = c._ledger.memory.step = 2
    monkeypatch.setattr(outline_stereo, "estimate_height",
                        lambda *a, **k: dict(camera="cam_left_wrist", source="historical_wrist",
                                             step=1, coverage=.92, z=.8, z_error_mm=1.5))
    monkeypatch.setattr(outline_observer, "suggest_observer",
                        lambda *a: dict(camera="cam_right_wrist", planned_steps=10))
    row, = c.measure_candidates([dict(outlines=pair, limits_mm=[39, 42])], step=2)
    assert row["spacing_review"]["status"] == "uncertain"
    assert "height" in row["observer_option"]["note"]
    assert row["second_view"]["heights"]["A"]["step"] == 1
    assert c.memory(ids[0])["facts"]["outline/" + ids[0]]["wrist_step"] == 1
    assert c._ledger.memory.step == 2


def test_obscured_historical_estimate_is_visible_but_not_saved_as_an_observation(monkeypatch):
    c, pair, ids = circles()
    c.now = c._ledger.memory.step = 2
    monkeypatch.setattr(outline_stereo, "estimate_height",
                        lambda *a, **k: dict(camera="cam_right_wrist", source="historical_wrist",
                                             prior_head="arm_occlusion", step=1,
                                             coverage=.8, z=.8, z_error_mm=19))
    row, = c.measure_candidates([dict(outlines=pair, limits_mm=[39, 42])], step=2)
    assert "unconfirmed" in str(row["spacing_review"]["unresolved"])
    assert row["second_view"]["heights"]["A"]["step"] == 1
    assert all("outline/" + oid not in c.memory(oid)["facts"] for oid in ids)


def test_supplied_world_boundary_has_no_unknown_height(monkeypatch):
    monkeypatch.setattr(outline_stereo, "estimate_height", lambda *a, **k: None)
    c = Camera()
    pair = [dict(xy=BLOCK.tolist()), face(c, BLOCK + [.09, 0])]
    row, = c.measure_candidates([dict(outlines=pair, limits_mm=[40, None])], step=0)
    result = row["spacing_review"]
    assert "unverified height B" in result["unresolved"]
    assert "possibly below minimum" in result["unresolved"]
    assert result["estimated_mm"][0] >= 0
