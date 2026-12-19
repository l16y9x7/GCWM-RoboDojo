"""Known planar boundaries supply advice, never a placement decision."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from GCWM import outline_stereo
from GCWM.placement import outline_advice

from .test_outline_vision import BLOCK, REGION, Camera, _image, face, project


def setup(label="destination", relation=False):
    c = Camera()
    m = c._ledger.memory
    m.lite_mode = True
    names = m.declare(["token", label])
    a, b = names["token"], names[label]
    item = dict(id=7, status="active", target="Place token inside target area", refs=[a, b])
    if relation:
        item.update(target="Fit", refs=[[a, "inside", b]])
    m.sync_plan(dict(milestones=[item], next_id=7))
    return c, m, item, a, b


def box(m, name, x, width=0.05, margin=0.001):
    m._scene(
        SimpleNamespace(
            kwargs=dict(
                op="protect",
                name=name,
                center=[x, 0, 0.79],
                size=[width, width, 0.02],
                margin=margin,
            ),
            summary={},
            index=len(m.boxes),
        )
    )


def test_reuse_only_at_bound_endpoint_and_goal():
    c, m, item, a, b = setup()
    source = face(c, BLOCK + [0.04, 0])
    xy = np.array(REGION)
    spec = dict(outlines=[source, dict(xy=xy, error_mm=1)])
    (row,) = c.measure_candidates([spec], step=0)
    xy[:] = 0
    row["containment"] = "inside"
    assert not m.boxes and not m._measurements
    notice = outline_advice(c, item, "", 0)
    assert notice["containment"] == "outside" and notice["center_margin_mm"] > 0
    assert notice["advisory"] and notice["containment_margin_mm"] == pytest.approx(-15)
    assert isinstance(outline_advice(c, dict(item, id=17), "", 0), str)
    assert isinstance(outline_advice(c, dict(item, refs=[b, a]), "", 0), str)
    (new,) = c.measure_candidates([dict(outlines=[face(c, BLOCK)])], step=0)
    assert new["containment"] == "inside"
    assert outline_advice(c, item, "", 0)["containment"] == "inside"
    m.physical_epoch += 1
    (stale,) = c.measure_candidates([dict(outlines=[source])], step=0)
    assert stale["status"] == "unknown"
    assert isinstance(outline_advice(c, item, "", 0), str)


def test_conflict_does_not_survive_an_explicit_fresh_observation():
    c, m, item, a, b = setup()
    spec = dict(outlines=[face(c, BLOCK), dict(xy=REGION)])
    failed = dict(outlines=[dict(rc=[], z=0.8), dict(xy=REGION)])
    c.measure_candidates([spec], step=0)
    c.measure_candidates([failed], step=0)
    assert isinstance(outline_advice(c, item, "", 0), str)
    c.measure_candidates([spec], step=0)
    assert outline_advice(c, item, "", 0)["containment"] == "inside"
    m.geometry += 1
    assert isinstance(outline_advice(c, item, "", 0), str)


@pytest.mark.parametrize("order", [False, True])
def test_competing_regions_never_select_a_favorable_candidate(order):
    c, _, item, _, _ = setup()
    queries = [
        dict(outlines=[face(c, BLOCK), dict(xy=np.array(REGION) + [x, 0])]) for x in [0, 0.1]
    ]
    answers = c.measure_candidates(queries[::-1] if order else queries, step=0)
    assert {r["containment"] for r in answers} == {"inside", "outside"}
    assert isinstance(outline_advice(c, item, "", 0), str)


def test_distinct_subject_hypotheses_with_one_region_do_not_pick_a_winner():
    c, _, item, _, _ = setup()
    queries = [dict(outlines=[face(c, BLOCK + [d, 0]), dict(xy=REGION)]) for d in [0, 0.05]]
    c.measure_candidates(queries, step=0)
    assert outline_advice(c, item, "", 0)["containment"] == "unknown"


@pytest.mark.parametrize("label", ["outer box", "container", "support", "side wall", "platform"])
def test_outer_proxies_are_not_inner_regions(label):
    c, m, item, a, b = setup(label)
    box(m, a, 0.04)
    box(m, b, 0, 0.1)
    (row,) = c.measure_candidates([dict(outlines=[face(c, BLOCK)])], step=0)
    assert row["status"] == "unknown"
    assert isinstance(outline_advice(c, item, "", 0), str)


@pytest.mark.parametrize(
    "label,relation", [("usable area", False), ("目标区域", True), ("target_zone", True)]
)
def test_automatic_contour_fit_uses_actual_rgb_not_the_padded_proxy(label, relation):
    c, m, item, a, b = setup(label, relation)
    box(m, a, 0.033)
    box(m, b, 0, 0.1, margin=0.002)
    c.frame = np.zeros_like(_image())
    assert outline_advice(c, item, "", 0)["containment"] == "unknown"
    rc = project(c, BLOCK + [0.04, 0], 0.8)
    cv2.fillPoly(c.frame, [np.rint(rc[:, ::-1]).astype(np.int32)], (220, 190, 160))
    result = outline_advice(c, item, "", 0)
    assert result["advisory"] and result["boundary"] == "declared_area"
    assert result["center_margin_mm"] > 0
    assert result["containment_margin_mm"] == pytest.approx(-15, abs=3.5)
    assert result["containment"] == "outside"
    m._holds["right"] = dict(entity=a)
    assert isinstance(outline_advice(c, item, "", 0), str)


def test_stereo_is_separate_and_height_error_is_retained(monkeypatch):
    c = Camera()
    second = dict(camera="other", z=0.812, z_error_mm=3, coverage=0.9)
    monkeypatch.setattr(outline_stereo, "estimate_height", lambda *a, **k: second)
    source = dict(face(c, BLOCK), z_error_mm=8)
    (r,) = c.measure_candidates([dict(outlines=[source, dict(xy=REGION)])], step=0)
    comparison = r["second_view"]
    assert r["sources"][0]["z"] == 0.8
    assert comparison["heights"] == {"A": second}
    assert comparison["error_mm"] >= r["error_mm"]
    assert comparison["containment_margin_mm"] != r["containment_margin_mm"]
    assert r["advisory"] and r["evidence_id"] is None

    def missing(*args, **kwargs):
        raise OSError("no additional camera")

    monkeypatch.setattr(outline_stereo, "estimate_height", missing)
    (fallback,) = c.measure_candidates([dict(outlines=[source, dict(xy=REGION)])], step=0)
    assert "second_view" not in fallback
    assert fallback["containment_margin_mm"] == r["containment_margin_mm"]
