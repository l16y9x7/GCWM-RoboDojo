"""The Lite display reduces repeated prose, never the Python measurement."""

from copy import deepcopy

import pytest

from GCWM.lite_measure_display import project_measurement


def test_axis_estimate_keeps_uncertainty_and_actionable_second_view():
    row = dict(
        index=2, step=31, advisory=True, axis=[0, -1], axis_gap_mm=53.1, axis_error_mm=8,
        spacing_review=dict(status="uncertain", required_mm=[20, 60], estimated_mm=[45.1, 61.1],
                            unresolved=["possibly above maximum", "unverified height B"],
                            finding="The estimate alone cannot confirm spacing."),
        observer_option=dict(camera="right", step=31, move_both={"left": {"hold": True}},
                             note="Projection only. Remeasure.", planned_steps=2),
        height_sensitivity=dict(axis_gap_mm_per_mm=[0.1, -0.6]),
        assumption="Fixed marks at stated heights. Sensitivity per +1 mm in A,B order."
                   " No independent height match.",
        overlays=["features.png"],
    )
    original = deepcopy(row)
    shown = project_measurement(row)
    assert row == original and project_measurement(shown) == shown
    assert "advisory" not in shown
    assert shown["spacing_review"] == {k: v for k, v in row["spacing_review"].items() if k != "finding"}
    assert dict(shown["observer_option"], step=shown["step"]) == row["observer_option"]
    assert "No independent height match." in shown["assumption"]
    for key in ("axis", "axis_gap_mm", "axis_error_mm", "overlays", "height_sensitivity"):
        assert shown[key] == row[key]
    assert len(repr(shown)) < len(repr(row))


def test_expanded_axis_has_no_unrelated_containment_verdict():
    row = dict(index=0, step=4, advisory=True, status="conditional", evidence_id=None,
               axis=[0, 1], axis_gap_mm=-2, axis_error_mm=3, edge_gap_mm=0, error_mm=4,
               containment_margin_mm=-14, center_margin_mm=-8, containment="outside",
               sources=[dict(camera="left", z=0.4, z_error_mm=5)],
               second_view=dict(advisory=True, axis_gap_mm=10, axis_error_mm=1))
    shown = project_measurement(row)
    assert (shown["axis_gap_mm"], shown["axis_error_mm"]) == (-2, 3)
    assert shown["second_view"] == dict(axis_gap_mm=10, axis_error_mm=1)
    assert shown["sources"] == row["sources"] and shown["status"] == "conditional"
    assert not shown.keys() & {"containment", "edge_gap_mm", "spacing_review", "evidence_id"}


def test_verify_advice_preserves_conflicting_estimates_and_sources():
    row = dict(
        refs=["O3", "O4"], step=13, advisory=True, edge_gap_mm=77, error_mm=19,
        limits_mm=[20, 60], next="Check heights.",
        second_view=dict(advisory=True, heights={"A": dict(camera="right", z=.75, z_error_mm=7)},
                         edge_gap_mm=53, error_mm=28, spacing="borderline"),
        graph_check=dict(advisory=True, heights={"A": dict(source="stereo_history", step=12)},
                         edge_gap_mm=52, error_mm=27, spacing="borderline"),
        spacing_review=dict(status="uncertain", required_mm=[20, 60], estimated_mm=[25, 96],
                            unresolved=["possibly above maximum"], finding="Check the fitted plane."),
    )
    original = deepcopy(row)
    shown = project_measurement(row)
    assert row == original and "limits_mm" not in shown
    for key in ("second_view", "graph_check"):
        assert dict(shown[key], advisory=True) == row[key]
    for key in ("edge_gap_mm", "error_mm", "refs", "next", "spacing_review"):
        assert shown[key] == row[key]
    row["limits_mm"] = [0, 80]
    assert project_measurement(row)["limits_mm"] == [0, 80]


def test_region_advice_only_deduplicates_identical_unsigned_distance():
    row = dict(refs=["X", "Y"], step=9, boundary="submitted_xy", advisory=True,
               containment="inside", containment_margin_mm=4, error_mm=2,
               second_view=dict(advisory=True, containment="outside", edge_gap_mm=0,
                                containment_margin_mm=-6, error_mm=3),
               graph_check=dict(advisory=True, containment="inside", edge_gap_mm=3,
                                containment_margin_mm=3, error_mm=1))
    shown = project_measurement(row)
    assert shown["graph_check"] == dict(containment="inside", containment_margin_mm=3, error_mm=1)
    assert shown["second_view"]["edge_gap_mm"] == 0
    assert shown["second_view"]["containment_margin_mm"] == -6


@pytest.mark.parametrize("overrides", [
    dict(status="unknown", reason="No fit"), dict(evidence_id="M5"), dict(advisory=False),
])
def test_unrelated_or_unrecognized_outputs_are_untouched(overrides):
    row = dict(index=0, step=0, advisory=True, containment_margin_mm=2, error_mm=4)
    row.update(overrides)
    assert project_measurement(row) == row
    other = dict(index=0, step=0, advisory=True, error_mm=4)
    assert project_measurement(other) == other
