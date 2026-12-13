"""Offline table clearance and head projections for comparative layout previews."""

import json
from copy import deepcopy

import pytest

np = pytest.importorskip("numpy")

from GCWM.hosts.layout_geometry import head_resolution, shifted_scene  # noqa: E402
from GCWM.hosts.robodojo_sight import head_view  # noqa: E402


def box(x=0., y=0., z=.79, margin=0.):
    return dict(center=[x, y, z], size=[.04, .04, .04], margin=margin)


def scene(target, **others):
    return dict(obstacles=dict(base=target, **others),
                payloads={"left": dict(size=[.1] * 3, offset=[0., 0., .05], margin=.01)})


def test_translation_owns_its_boxes_and_leaves_payload_in_the_wrist_frame():
    current = scene(box(-.168, .052), pin=box(.16, -.12))
    old = deepcopy(current)
    delta = np.array([.15, -.10])
    trial, sweep = shifted_scene(current, "base", delta)
    assert sweep == dict(clear=True, blockers=[])
    assert trial["obstacles"]["base"]["center"] == pytest.approx([-.018, -.048, .79])
    assert current == old and trial["payloads"] == current["payloads"]
    assert trial["obstacles"]["pin"] == current["obstacles"]["pin"]
    assert delta.tolist() == [.15, -.10]
    trial["obstacles"]["pin"]["center"][0] = 10
    trial["obstacles"]["base"]["size"][0] = 10
    trial["payloads"]["left"]["offset"][0] = 10
    assert current == old
    with pytest.raises(ValueError, match="support"):
        shifted_scene(current, "left_payload", delta)


def test_only_selected_obstacle_moves_when_two_names_share_the_same_box():
    shared = box()
    current = scene(shared, reference=shared)
    trial, sweep = shifted_scene(current, "base", (.1, 0.))
    assert trial["obstacles"]["reference"] == shared
    assert trial["obstacles"]["base"]["center"][0] == .1
    assert sweep == dict(clear=False, blockers=["reference"])


@pytest.mark.parametrize("start,delta", [
    ((-.2, -.2), (.4, .4)),
    ((.2, .2), (-.4, -.4)),
])
def test_diagonal_sweep_checks_actual_crossing_not_the_enclosing_rectangle(start, delta):
    current = scene(box(*start), middle=box(), outside=box(-.1, .1), corner=box(-.04, .04),
                    overhead=box(z=.86))
    _, sweep = shifted_scene(current, "base", delta)
    assert sweep == dict(clear=False, blockers=["middle", "corner"])


@pytest.mark.parametrize("offset,blocked", [(.05, True), (.053, True), (.0531, False)])
def test_sweep_on_one_axis_includes_margins_on_both_boxes(offset, blocked):
    current = scene(box(-.1, margin=.005), neighbour=box(0, offset, margin=.008))
    _, sweep = shifted_scene(current, "base", [.2, 0])
    assert sweep["clear"] is not blocked
    assert sweep["blockers"] == (["neighbour"] if blocked else [])


@pytest.mark.parametrize("start,delta", [
    ((0., 0.), (.6751, 0.)),
    ((0., 0.), (-.6751, 0.)),
    ((0., 0.), (0., .4751)),
    ((0., 0.), (0., -.5751)),
    ((.68, 0.), (-.2, 0.)),
    ((-.69, .49), (0., 0.)),
])
def test_table_bounds_include_initial_and_final_padded_footprint(start, delta):
    _, sweep = shifted_scene(scene(box(*start, margin=.005)), "base", delta)
    assert sweep == dict(clear=False, blockers=["table_edge"])


def test_exact_fit_at_edge_and_baseline_overlap():
    current = scene(box(.675, .475, margin=.005), touching=box(.630, .475))
    trial, sweep = shifted_scene(current, "base", (0., 0.))
    assert trial == current and sweep == dict(clear=False, blockers=["touching"])
    _, sweep = shifted_scene(current, "base", (.005, .010))
    assert sweep == dict(clear=False, blockers=["table_edge", "touching"])


def test_projection_uses_centred_horizontal_spans_and_actual_top_without_padding():
    target = box(-.168, .052, .784, margin=.045)
    before = deepcopy(target)
    result = head_resolution(target)
    assert result == dict(in_frame=True, px_per_cm=[4.32, 3.30])
    assert target == before
    rows, cols, _ = head_view().project([[-.168, .047, .804], [-.168, .057, .804]])
    expected_y = np.hypot(rows[1] - rows[0], cols[1] - cols[0])
    assert result["px_per_cm"][1] == pytest.approx(expected_y, abs=.005)
    closer = head_resolution(box(-.168, -.048, .784))
    assert np.all(np.greater(closer["px_per_cm"], result["px_per_cm"]))


@pytest.mark.parametrize("target", [
    box(2., 0.), box(0., -.41, 1.5), box(*head_view().pos), box(np.nan), box(z=np.inf),
])
def test_missing_projection_has_no_nonfinite_values(target):
    result = head_resolution(target)
    assert result == dict(in_frame=False, px_per_cm=[None, None])
    json.dumps(result, allow_nan=False)
