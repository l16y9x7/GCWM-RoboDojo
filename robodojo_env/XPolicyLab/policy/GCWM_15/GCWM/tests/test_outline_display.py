"""The Lite summary answers the requested relation. Python keeps all hypotheses."""

import ast
import json

import pytest

from GCWM import outline_observer, outline_stereo
from GCWM.visual_batch import outline_display

from .test_outline_vision import BLOCK, REGION, Camera, circles, face


@pytest.mark.parametrize("axis", [None, [1, 0]])
def test_spacing_print_follows_combined_conclusion_and_preserves_details(monkeypatch, axis):
    camera, pair, _ = circles()
    monkeypatch.setattr(outline_stereo, "estimate_height", lambda *a, **k: None)
    monkeypatch.setattr(
        outline_observer,
        "suggest_observer",
        lambda *a: dict(camera="cam_right_wrist", planned_steps=10),
    )
    rows = camera.measure_candidates([dict(outlines=pair, axis=axis, limits_mm=[39, 42])], step=0)
    (row,) = rows
    (shown,) = ast.literal_eval(str(rows))
    assert ast.literal_eval(str(row)) == shown == outline_display(dict(row))
    assert shown["spacing_review"] == row["spacing_review"]
    assert shown["spacing_review"]["status"] == "uncertain"
    assert shown["observer_option"] == row["observer_option"]
    assert shown["height_sensitivity"] == row["height_sensitivity"]
    value, error = ("edge_gap_mm", "error_mm") if axis is None else ("axis_gap_mm", "axis_error_mm")
    assert shown[value] == row[value] and shown[error] == row[error]
    assert "containment" not in str(rows) and "spacing" not in shown and "status" not in shown
    assert "spacing" not in shown.get("graph_check", {})
    assert row["status"] == "conditional" and row["containment"] == "outside"
    assert row["spacing"] == "borderline" and row["graph_check"]["heights"]
    assert json.loads(json.dumps(row)) == dict(row)
    assert len(str(row)) < len(str(dict(row)))
    row["my_note"] = "requested diagnostic"
    assert repr(row) == repr(dict(row))


def test_signed_axis_without_limits_has_no_pass_or_fit_claim():
    camera = Camera()
    pair = [face(camera, BLOCK), face(camera, BLOCK + [0.09, 0])]
    (row,) = camera.measure_candidates([dict(outlines=pair, axis=[-1, 0])], step=0)
    shown = ast.literal_eval(str(row))
    assert shown["axis_gap_mm"] < 0 and shown["axis"] == [-1, 0]
    assert not shown.keys() & {"spacing_review", "containment_review", "containment"}


def test_containment_review_prioritizes_full_boundary_over_centroid():
    camera = Camera()
    specs = [
        dict(outlines=[face(camera, BLOCK + [d, 0]), dict(xy=REGION, error_mm=1)])
        for d in (0.0, 0.025, 0.04)
    ]
    rows = camera.measure_candidates(specs, step=0)
    shown = ast.literal_eval(str(rows))
    assert [r["containment_review"]["status"] for r in shown] == ["inside", "uncertain", "outside"]
    assert shown[-1]["containment_review"]["margin_range_mm"][1] < 0
    assert shown[-1]["containment_margin_mm"] < 0 < rows[-1]["center_margin_mm"]
    assert "edge_gap_mm" not in shown[-1]
    assert "center_margin_mm" not in shown[-1]


def test_conflicting_height_hypotheses_never_show_an_unqualified_fit():
    row = dict(
        status="conditional",
        advisory=True,
        containment="inside",
        containment_margin_mm=5,
        error_mm=1,
        second_view=dict(containment="outside", containment_margin_mm=-2, error_mm=1),
    )
    assert outline_display(row)["containment_review"] == dict(
        status="uncertain", margin_range_mm=[-3, 6]
    )
    assert row["containment"] == "inside" and "containment_review" not in row


def test_unmeasured_and_non_lite_outputs_unchanged():
    camera = Camera()
    (bad,) = camera.measure_candidates([dict(outlines=[])], step=0)
    assert type(bad) is dict and bad["status"] == "unknown" and "reason" in bad
    camera._lite_mode = False
    pair = [face(camera, BLOCK), dict(xy=REGION)]
    (row,) = camera.measure_candidates([dict(outlines=pair)], step=0)
    assert type(row) is dict and "containment_review" not in row
