"""Measured insertion needs independently identified features, including at contact."""

from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.contact_evidence import ContactReference
from GCWM.contact_identity import validate_identities

AXIS = [0., 0., -1.]
TIP = np.array([.25, -.15, .89])
ENTRY = TIP + [0., 0., -.024]
SECOND = np.array([.02, 0., 0.])


def marks(tip, entrance, views=2):
    return dict(tip_xyz=tip, surface_xyz=entrance,
                position_errors_m=[.001675, .002083], lateral_errors_m=[.0012, .0013],
                error_m=.0029, distinct=views == 2, distinct_views=views)


def check(*measurements, entry=ENTRY, previous=None):
    return validate_identities(measurements, TIP, entry, AXIS, .003, previous=previous)


def test_copying_the_tip_over_an_offset_entrance_cannot_certify_contact():
    entry = TIP + [.005, 0., 0.]
    copied = marks(TIP, TIP, 0)
    issue = check(copied, entry=entry)
    assert issue["alignment"] == "unknown" and "entrance" in issue["reason"]
    assert issue["next_action"]


def test_secondary_feature_requires_its_own_identity_even_if_the_first_is_clear():
    first = marks(TIP, ENTRY)
    copied = marks(TIP + SECOND, TIP + SECOND, 0)
    issue = check(first, copied)
    assert issue["alignment"] == "uncertain" and "Pair 2" in issue["reason"]
    # An identical, unresolved prior observation cannot establish identity.
    assert check(first, copied, previous=[first, copied]) == issue
    previous = [first, marks(TIP + SECOND, ENTRY + SECOND)]
    mismatch = check(first, copied, previous=previous)
    assert mismatch["alignment"] == "unknown" and "entrance" in mismatch["reason"]


@pytest.mark.parametrize("mm", [4.5, 6.5])
def test_shared_translation_cannot_cancel_individual_registration_error(mm):
    # 4.5 mm is within the 3D allowance but exceeds the transverse allowance.
    # 6.5 mm exceeds both, yet would pass using the combined position error.
    shift = np.array([mm / 1000, 0., 0.])
    moved = marks(TIP + shift, ENTRY + shift)
    issue = check(moved)
    assert issue["alignment"] == "unknown" and "tip" in issue["reason"]
    first, second = marks(TIP, ENTRY), marks(TIP + SECOND, ENTRY + SECOND)
    moved_second = marks(TIP + SECOND + shift, ENTRY + SECOND + shift)
    if mm == 6.5:
        assert check(first, moved_second, previous=[first, second])["alignment"] == "unknown"


def test_real_contact_uses_independent_anchors_or_registered_history():
    # The current pixel pair overlaps. Tip and entry registration support contact.
    near = TIP + [.0002, 0., -.0003]
    first = marks(TIP, TIP, 0)
    assert check(first, entry=near) is None
    legacy = dict(first, lateral_error_m=.0025)
    legacy.pop("lateral_errors_m")
    assert check(legacy, entry=near) is None
    # History contains a previously distinct pair projected to the current pose.
    second = marks(TIP + SECOND, TIP + SECOND, 0)
    prior = [marks(TIP, near), marks(TIP + SECOND, near + SECOND)]
    assert check(first, second, entry=near, previous=prior) is None
    # A loose registration match alone cannot certify coincident landmarks.
    issue = check(first, entry=TIP + [.0025, 0., 0.])
    assert issue["alignment"] == "uncertain"


def test_one_resolving_view_and_small_registration_refinement_are_usable():
    shift = np.array([.0005, .0001, 0.])
    first = marks(TIP + shift, ENTRY + shift, 1)
    second = marks(TIP + SECOND, ENTRY + SECOND, 1)
    assert check(first, second) is None
    assert check(first, marks(TIP + SECOND, TIP + SECOND + [0., 0., -.001], 1))


def test_world_axis_controls_lateral_and_depth_registration_errors():
    entry = TIP + [.024, 0., 0.]
    # The larger axial allowance must not silently pad the lateral allowance.
    axial = [.0045, 0., 0.]
    lateral = [0., 0., .0045]
    for shift, ok in [(axial, True), (lateral, False)]:
        m = marks(TIP + shift, entry + shift)
        issue = validate_identities([m], TIP, entry, [2., 0., 0.], .003)
        assert (issue is None) == ok


def test_invalid_anchor_metadata_cannot_grant_identity():
    first = marks(TIP, ENTRY)
    assert check(first, previous=[])["alignment"] == "unknown"
    assert check(dict(first, position_errors_m=[np.nan, .001]))["alignment"] == "unknown"
    assert check(first, entry=[np.nan] * 3)["alignment"] == "unknown"


def test_registration_follows_grasp_and_is_independent_of_returned_measurements():
    wrist = SimpleNamespace(tcp_pos=TIP + [0., 0., .04], eef_quat=[1., 0., 0., 0.])
    first = dict(marks(TIP, ENTRY.copy()), step=2)
    second = marks(TIP + SECOND, ENTRY + SECOND)
    axis = np.asarray(AXIS)
    reference = ContactReference.capture(wrist, ENTRY, axis, [first, second])
    first["surface_xyz"][:] = 0.
    second["position_errors_m"][0] = 1.
    assert reference.at(wrist, ENTRY, axis, .003, 2) is None
    retargeted = reference.at(wrist, ENTRY + SECOND, axis, .003, 3)
    assert all(m["tip_only"] for m in retargeted)
    wrist.tcp_pos += ENTRY - TIP
    previous = reference.at(wrist, ENTRY, axis, .003, 3)
    assert previous[1]["position_errors_m"][0] < .002
    at_contact = [marks(ENTRY + dx, ENTRY + dx, 0) for dx in (0., SECOND)]
    reversed_history = reference.at(wrist, ENTRY, -axis, .003, 3)
    refused = validate_identities(at_contact, ENTRY, ENTRY, -axis, .003, previous=reversed_history)
    assert refused["pair_index"] == 1 and refused["alignment"] == "uncertain"
    assert validate_identities(at_contact, ENTRY, ENTRY, AXIS, .003, previous=previous) is None
    assert validate_identities(at_contact, ENTRY, ENTRY, AXIS, .003)["pair_index"] == 1


@pytest.mark.parametrize("step", [2, 3])
def test_retarget_preserves_rigid_tips_but_requires_independent_new_entrances(step):
    wrist = SimpleNamespace(tcp_pos=TIP + [0., 0., .04], eef_quat=[1., 0., 0., 0.])
    axis = np.asarray(AXIS)
    labels = ("first", "second")
    old = [dict(marks(TIP + d, ENTRY + d), step=2) for d in (0., SECOND)]
    ref = ContactReference.capture(wrist, ENTRY, axis, old, labels)
    new = ENTRY + [0., 0., .012]
    current = [dict(marks(TIP + d, new + d), step=step) for d in (0., SECOND)]
    prior, repeated = ref.sources(wrist, new, axis, .003, step, labels)
    assert repeated is None
    assert check(*current, entry=new, previous=prior) is None
    # An acceptable refinement at the new destination must not reset the grip.
    current[1]["tip_xyz"] += [.002, 0., 0.]
    assert check(*current, entry=new, previous=prior) is None
    ref.remember(current, wrist=wrist, axis=axis, labels=labels, entry=new, tolerance=.003)
    prior = ref.at(wrist, new, axis, .003, step + 1, labels)
    np.testing.assert_allclose(prior[1]["tip_xyz"], TIP + SECOND)
    np.testing.assert_allclose(prior[1]["surface_xyz"], new + SECOND)
    current[1]["tip_xyz"] += [.0045, 0., 0.]
    assert check(*current, entry=new, previous=prior)["pair_index"] == 1
    same = ref.same_step(step, labels)
    issue = validate_identities(current, TIP, new, axis, .003, same_step=same)
    assert issue["pair_index"] == 1 and issue["alignment"] == "unknown"


def test_old_target_cannot_verify_coincident_secondary_contact():
    wrist = SimpleNamespace(tcp_pos=TIP + [0., 0., .04], eef_quat=[1., 0., 0., 0.])
    axis = np.asarray(AXIS)
    frame = [dict(marks(TIP + d, ENTRY + d), step=2) for d in (0., SECOND)]
    ref = ContactReference.capture(wrist, ENTRY, axis, frame)
    wrist.tcp_pos += ENTRY - TIP
    shifted = ENTRY + [.01, 0., 0.]
    observed = [marks(ENTRY, shifted), marks(ENTRY + SECOND, ENTRY + SECOND, 0)]
    prior = ref.at(wrist, shifted, axis, .003, 3)
    issue = validate_identities(observed, ENTRY, shifted, axis, .003, previous=prior)
    assert issue["pair_index"] == 1 and issue["alignment"] == "uncertain"


def test_first_accepted_marks_stay_fixed_at_each_endpoint():
    wrist = SimpleNamespace(tcp_pos=TIP + [0., 0., .04], eef_quat=[1., 0., 0., 0.])
    first = dict(marks(TIP, ENTRY), step=2)
    reference = ContactReference.capture(wrist, ENTRY, np.asarray(AXIS), [first])
    assert reference.same_step(3) is None
    updated = dict(marks(TIP, ENTRY + [.0005, 0., 0.]), step=3)
    reference.remember([updated])
    updated["surface_xyz"] += [.0065, 0., 0.]
    reference.remember([updated])
    assert reference.same_step(2) is None
    np.testing.assert_allclose(reference.same_step(3)[0]["surface_xyz"], ENTRY + [.0005, 0., 0.])
    previous = reference.at(wrist, ENTRY, np.asarray(AXIS), .003, 3)
    np.testing.assert_allclose(previous[0]["surface_xyz"], ENTRY)


@pytest.mark.parametrize("target_correction", [0., .0031])
def test_turning_about_a_tip_rejects_a_stale_companion_tip(target_correction):
    wrist = SimpleNamespace(tcp_pos=TIP + [0., 0., .04], eef_quat=[1., 0., 0., 0.])
    axis = np.asarray(AXIS)
    frame = [dict(marks(TIP + d, ENTRY + d), step=2) for d in (0., SECOND)]
    target = ENTRY + [target_correction, 0., 0.]
    ref = ContactReference.capture(wrist, target, axis, frame)
    angle = np.deg2rad(15.)
    wrist.eef_quat = [np.cos(angle / 2), 0., 0., np.sin(angle / 2)]
    prior = ref.at(wrist, ENTRY, axis, .003, 3)
    # The old 5.4 mm gate admitted a 5.22 mm disagreement between rigid tips.
    issue = check(*frame, previous=prior)
    assert issue["pair_index"] == 1 and "tip" in issue["reason"] and issue["next_action"]
    corrected = marks(prior[1]["tip_xyz"], ENTRY + SECOND)
    assert check(frame[0], corrected, previous=prior) is None


@pytest.mark.parametrize("source", ["previous", "same_step"])
def test_only_measurement_bounds_determine_rigid_tip_consistency(source):
    first = marks(TIP, ENTRY)
    second = marks(TIP + SECOND, ENTRY + SECOND)
    history = {source: [first, second]}
    # The combined lateral bound is 2 mm and the 3D bound is 3.35 mm.
    # A wide task clearance cannot make a different tip the same landmark.
    for shift, ok in [([.0019, 0., 0.], True), ([.0021, 0., 0.], False),
                      ([0., 0., .0033], True), ([0., 0., .0034], False)]:
        current = marks(TIP + SECOND + shift, ENTRY + SECOND)
        current["lateral_errors_m"][0] = .0008
        issue = validate_identities([first, current], TIP, ENTRY, AXIS, .01, **history)
        assert (issue is None) == ok


def test_changed_direction_preserves_conflict_checks_in_the_same_image_and_later_views():
    wrist = SimpleNamespace(tcp_pos=TIP + [0., 0., .04], eef_quat=[1., 0., 0., 0.])
    first = dict(marks(TIP, ENTRY), step=2)
    second = dict(marks(TIP + SECOND, ENTRY + SECOND), step=2)
    axis = np.asarray(AXIS)
    changed = axis + [.001, 0., 0.]
    changed /= np.linalg.norm(changed)
    reference = ContactReference.capture(wrist, ENTRY, axis, [first, second])
    for step in (2, 3, 4):
        if step < 4:
            reference.remember([dict(first, step=step), dict(second, step=step)])
        prior, repeated = reference.sources(wrist, ENTRY, changed, .003, step)
        assert (prior is None) == (step == 2)
        assert (repeated is None) == (step == 4)
        assert validate_identities([first, second], TIP, ENTRY, changed, .003,
                                   previous=prior, same_step=repeated) is None
        delta = SECOND + [.0065, 0., 0.]
        issue = validate_identities([first, marks(TIP + delta, ENTRY + delta)],
                                    TIP, ENTRY, changed, .003, previous=prior, same_step=repeated)
        assert issue["pair_index"] == 1 and issue["alignment"] == "unknown"
    prior, repeated = reference.sources(wrist, ENTRY, axis, .003, 4)
    assert prior is not None and repeated is None


@pytest.mark.parametrize("step", [2, 3])
def test_new_label_preserves_older_labels_and_gets_its_own_capture_step(step):
    wrist = SimpleNamespace(tcp_pos=TIP + [0., 0., .04], eef_quat=[1., 0., 0., 0.])
    axis = np.asarray(AXIS)
    first, second, third = [dict(marks(TIP + d, ENTRY + d), step=2) for d in (0., SECOND, -SECOND)]
    reference = ContactReference.capture(wrist, ENTRY, axis, [first, second], ("one", "two"))
    labels = ("one", "three", "two")
    observed = [dict(m, step=step) for m in (first, third, second)]
    prior, repeated = reference.sources(wrist, ENTRY, axis, .003, step, labels)
    assert validate_identities(observed, TIP, ENTRY, axis, .003,
                               previous=prior, same_step=repeated) is None
    dx = SECOND + [.0065, 0., 0.]
    bad = [*observed[:2], marks(TIP + dx, ENTRY + dx)]
    issue = validate_identities(bad, TIP, ENTRY, axis, .003, previous=prior, same_step=repeated)
    assert issue["pair_index"] == 2 and issue["alignment"] == "unknown"
    reference.remember(observed, wrist=wrist, axis=axis, labels=labels)
    same_capture = reference.at(wrist, ENTRY, axis, .003, step, labels)
    assert same_capture is None or same_capture[1] is None
    prior, repeated = reference.sources(wrist, ENTRY, axis, .003, step + 1, labels)
    assert repeated is None
    assert [m["step"] for m in prior] == [2, step, 2]
    assert validate_identities(observed, TIP, ENTRY, axis, .003, previous=prior) is None


def test_relabeling_the_same_image_cannot_verify_coincidence_or_move_the_anchor():
    near = TIP + [.0002, 0., -.0003]
    first = marks(TIP, near)
    second = marks(TIP + SECOND, near + SECOND)
    frame = [first, second]
    coincident = [first, marks(TIP + SECOND, TIP + SECOND, 0)]
    # Same pixel geometry. Only the independently observed earlier frame counts as proof.
    assert validate_identities(coincident, TIP, near, AXIS, .003, previous=frame) is None
    issue = validate_identities(coincident, TIP, near, AXIS, .003, same_step=frame)
    assert issue["pair_index"] == 1 and issue["alignment"] == "uncertain"
    assert validate_identities(frame, TIP, near, AXIS, .003, same_step=frame) is None

    shifted = [first, marks(TIP + SECOND + [.0065, 0., 0.], near + SECOND + [.0065, 0., 0.])]
    issue = validate_identities(shifted, TIP, near, AXIS, .003, same_step=frame)
    assert issue["pair_index"] == 1 and issue["alignment"] == "unknown"
