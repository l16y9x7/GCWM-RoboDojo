"""Grasp checks in known world poses, independent of vision and trajectory planning."""

import json

import pytest

from GCWM.grasp_geometry import assess_grasp, grasp_issue, normalize_grasp

np = pytest.importorskip("numpy")

from GCWM.hosts import robodojo_kinematics as kin  # noqa: E402


def grasp(**kwargs):
    return {**dict(contacts=[[0, -.01, 0], [0, .01, 0]], width_mm=20, error_mm=1), **kwargs}


def test_normalization_copies_numpy_measurements_as_plain_data():
    points = np.array(grasp()["contacts"])
    data = normalize_grasp(grasp(contacts=points, width_mm=np.int64(20), error_mm=np.float32(1)))
    points[:] = 1
    assert data == json.loads(json.dumps(data)) == grasp()


@pytest.mark.parametrize("bad", [
    None, [], {"contacts": [[0, 1, 2], [0, 3, 2]], "width_mm": 30},
    grasp(pose=None), grasp(contacts=[0, 3, 2]), grasp(contacts=[[0, 1], [0, 1]]),
    grasp(contacts=[[0, 3, 2], [0, 1]]), grasp(contacts=[[0, 1, 2], [False, 3, 2]]),
    grasp(contacts=[[0, 1, 2], [0, 3, np.nan]]), grasp(contacts=[[0, 1, 2], [0, "3", 2]]),
    grasp(width_mm=np.inf), grasp(width_mm=0), grasp(width_mm=True), grasp(width_mm=[30]),
    grasp(error_mm=np.bool_(False)), grasp(error_mm=-1), grasp(error_mm=np.nan),
])
def test_reject_invalid_grasp(bad):
    with pytest.raises(ValueError):
        normalize_grasp(bad)


def test_rack_front_edge_and_narrow_entry_fail_for_distinct_reasons():
    # Camera-based estimates from the upper compartment in batch 53445b9a.
    # At the first stop the near edge is still 6.1 mm ahead of the pad midpoint.
    data = normalize_grasp(grasp(contacts=[[-.0224, .062, .952], [.0196, .062, .952]],
                                 width_mm=43, error_mm=.5))
    rotation = kin.orientation(0, 0, 0)
    edge = grasp_issue(data, [-.0014, .0559, .952], rotation, 46)
    assert "depth" in edge and "6.10" in edge
    # A deeper route cleared the dividers by narrowing the opening below 26 mm.
    narrow = grasp_issue(data, [.0019, .0685, .9521], rotation, 25.2)
    assert "gap" in narrow and "50.60" in narrow


@pytest.mark.parametrize("angles", [(0, 0, 0), (90, 0, 180), (-40, 83, 128)])
def test_local_frame_and_gap_limit_are_invariant_to_world_pose_and_contact_order(angles):
    tcp = np.array([.27, -.08, .96])
    rot = kin.orientation(*angles)
    # The wider entry cross section governs here. A 2 mm offset and 1 mm
    # uncertainty add 6 mm across the two sides. All pad boundaries are inclusive.
    points = tcp + np.array([[-9, -8, 7], [4, 12, -7]]) @ rot.T / 1000
    for contacts in (points, points[::-1]):
        data = normalize_grasp(grasp(contacts=contacts, width_mm=24))
        assert grasp_issue(data, tcp, rot, 30) is None
        reason = grasp_issue(data, tcp, rot, 29.99)
        assert "gap" in reason and "30.00" in reason


def test_widest_measurement_governs_and_small_parts_do_not_have_a_fixed_minimum_width():
    data = normalize_grasp(grasp(width_mm=14))
    assert "gap" in grasp_issue(data, np.zeros(3), np.eye(3), 21.99)
    assert grasp_issue(data, np.zeros(3), np.eye(3), 22) is None
    small = normalize_grasp(grasp(contacts=[[0, -.001, 0], [0, .001, 0]],
                                  width_mm=2, error_mm=.25))
    assert grasp_issue(small, np.zeros(3), np.eye(3), 2.5) is None


@pytest.mark.parametrize("first,second,issue", [
    ((-9.1, -10, 0), (0, 10, 0), "depth"),
    ((0, -10, 0), (4.1, 10, 0), "depth"),
    ((0, -10, -7.1), (0, 10, 0), "transverse"),
    ((0, -10, 0), (0, 10, 7.1), "transverse"),
    ((0, -10, 0), (0, -10, 0), "closing axis"),
    ((0, 2, 0), (0, 12, 0), "closing axis"),
    ((0, -1, 0), (0, 1, 0), "closing axis"),
    ((-6, -2, 0), (3, 2, 0), "closing axis"),
    ((0, -2, -4), (0, 2, 4), "closing axis"),
])
def test_each_pad_must_cover_an_opposing_mark_even_with_error(first, second, issue):
    data = normalize_grasp(grasp(contacts=np.array([first, second]) / 1000))
    assert issue in grasp_issue(data, np.zeros(3), np.eye(3), 46)


@pytest.mark.parametrize("depth,transverse,error,axis", [
    (4.10, 0., 1., "depth"), (2.64, 0., 2.4, "depth"), (1.10, 0., 4.5, "depth"),
    (-9.5, 0., 1., "depth"), (0., -5.82, 3., "transverse"), (0., 7., 2., "transverse"),
])
def test_lite_pad_margin_is_advisory_only_for_nominal_fit(depth, transverse, error, axis):
    tcp, rot = np.array([.23, .11, .89]), kin.orientation(48, -36, 89)
    local = np.array([[depth, -10, transverse], [0, 10, 0]])
    for pair in (local, local[::-1]):
        g = normalize_grasp(grasp(contacts=tcp + pair @ rot.T / 1000, error_mm=error))
        assert axis in grasp_issue(g, tcp, rot, 45)
        issue, note = assess_grasp(g, tcp, rot, 45, lite_mode=True)
        assert issue is None and axis in note
        issue, note = assess_grasp(g, tcp, rot, 20 + 2 * error - .01, lite_mode=True)
        assert "gap" in issue and note is None


@pytest.mark.parametrize("second,error,issue", [
    ((5.01, 10, 0), .5, "depth"), ((-10.01, 10, 0), .5, "depth"),
    ((0, 10, 8.01), .5, "transverse"), ((3.01, 10, 0), 3., "depth"),
    ((0, 10, -6.01), 3., "transverse"), ((0, -11, 0), 1., "closing axis"),
])
def test_lite_marginal_pad_does_not_mask_conflicting_geometry(second, error, issue):
    local = np.array([(5.5 - error, -10, 0), second])
    g = normalize_grasp(grasp(contacts=local / 1000, error_mm=error))
    reason, warning = assess_grasp(g, np.zeros(3), np.eye(3), 60, lite_mode=True)
    assert issue in reason and warning is None
