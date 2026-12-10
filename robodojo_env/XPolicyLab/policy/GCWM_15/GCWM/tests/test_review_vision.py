import json
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM import review_vision as vision
from GCWM.hosts.robodojo_native import Steps


@pytest.fixture
def robot(tmp_path):
    capture = Steps(tmp_path)
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)
    obs = dict(vision={c: dict(color=pixels) for c in vision.CAMERAS},
               state={"left_ee_pose": [-.2995, -.3523, .9215, .7071068, 0, 0, .7071068]})
    capture.record(obs, {})
    capture.record(obs, {})
    capture.record_sim_frame(1, dict(seq=1, images={c: pixels for c in vision.CAMERAS}))
    capture.on_delivery([dict(step=0, images={"cam_head": True}),
                         dict(step=1, sim_step=1, images={"cam_left_wrist": True})])()
    sam = SimpleNamespace(segment=lambda image, **kw: SimpleNamespace(found=False, score=None))
    host = SimpleNamespace(_primitives=SimpleNamespace(sam3_client=sam))
    return SimpleNamespace(_backend=SimpleNamespace(_capture=capture, toolkit=host))


def test_show_current_does_not_grant_actor_access_or_expose_filtered_history(robot):
    def show(**args):
        return vision.execute(robot, "show", args, 1)[1][0]

    capture = robot._backend._capture
    assert show() == capture.snapshot(1)["cam_head"]
    with pytest.raises(ValueError):
        capture.load_bytes("cam_head.png", 1)
    assert show(step=0) == capture.load_bytes("cam_head.png", 0)
    assert show(camera="cam_left_wrist", sim_step=1).startswith(b"\x89PNG")
    for args in [dict(step=0, camera="cam_left_wrist"), dict(sim_step=1), dict(step=2),
                 dict(camera="../private"), dict(step=True), dict(sim_step=None)]:
        with pytest.raises(ValueError):
            show(**args)


def test_geometry_uses_only_current_public_state(robot):
    def run(name, **args):
        data, images = vision.execute(robot, name, args, 1)
        assert not images and data["step"] == 1
        json.dumps(data, allow_nan=False)
        return data

    a, b = [-.18, 0, .8], [-.12, .01, .8]
    views = {c: [run("project", camera=c, xyz=p)["rc"] for p in (a, b)]
             for c in ("cam_head", "cam_left_wrist")}
    gap = run("approach_gap", views=views, direction=[1, 0, 0])
    assert gap["gap_m"] == pytest.approx(.06) and gap["error_m"] > 0
    point = run("triangulate", views={c: pair[0] for c, pair in views.items()})
    assert point["consistent"] and point["xyz"] == pytest.approx(a)
    assert run("intersect_plane", rc=views["cam_head"][0], z=.8)["xyz"] == pytest.approx(a)
    assert not run("locate", text_prompt="object")["found"]
    assert set(vars(robot._backend.toolkit._primitives)) == {"sam3_client"}


def test_seating_compares_observed_height_with_intended_offset(robot):
    def run(name, **args):
        return vision.execute(robot, name, args, 1)[0]

    points = [[-.18, 0, .8], [-.16, 0, .83]]
    views = {c: [run("project", camera=c, xyz=p)["rc"] for p in points]
             for c in ("cam_head", "cam_left_wrist")}
    args = dict(views=views, direction=[0, 0, 1])
    raised = run("approach_gap", **args, expected_gap_m=.01)
    assert raised["residual_m"] == pytest.approx(.02)
    assert raised["residual_bounds_m"][0] > 0
    aligned = run("approach_gap", **args, expected_gap_m=.03)
    assert aligned["gap_m"] == pytest.approx(.03)
    lo, hi = aligned["residual_bounds_m"]
    assert lo < 0 < hi
    wider = run("approach_gap", **args, expected_gap_m=.03, pixel_error_px=5)
    assert wider["residual_bounds_m"][1] > hi
    # A mismatched landmark cannot support a height estimate.
    views["cam_left_wrist"][1][0] += 70
    bad = run("approach_gap", **args, expected_gap_m=.03)
    assert bad["status"] == "unknown" and "residual_bounds_m" not in bad


def test_locate_uses_private_measurement_caches(robot):
    primitives = robot._backend.toolkit._primitives
    mask = np.zeros((480, 640), dtype=bool)
    mask[215:245, 310:340] = True
    primitives.sam3_client.segment = lambda image, **kw: SimpleNamespace(found=True, score=.99, mask=mask)
    primitives._scene = {"regions": ["actor"]}
    result, images = vision.execute(robot, "locate", {"text_prompt": "object"}, 1)
    assert not images and result["bbox"] == [310, 215, 340, 245]
    assert len(json.dumps(result, allow_nan=False)) < 6000
    assert primitives._scene == {"regions": ["actor"]}
    assert not hasattr(primitives, "_measured_heights")


def test_no_motion_or_unvalidated_dispatch(robot):
    assert {s["function"]["name"] for s in vision.specs()} == {
        "show", "locate", "project", "intersect_plane", "triangulate", "approach_gap"}
    for name, args in [("move_to", {}), ("__class__", {}), ("show", {"path": "private"}),
                       ("project", {"xyz": [0, 0, float("nan")]}), ("locate", {"text_prompt": ""})]:
        with pytest.raises(ValueError):
            vision.execute(robot, name, args, 1)
    with pytest.raises(ValueError, match="stale"):
        vision.execute(robot, "show", {}, 0)


def test_remote_segmentation_has_its_own_shrinking_deadline(monkeypatch):
    from GCWM.hosts.sam3_local import RemoteSam3

    client = RemoteSam3("http://unused", timeout_s=10)
    monkeypatch.setattr(RemoteSam3, "segment", lambda self, image: self.timeout_s)
    times = iter([20, 8, 7, 6, 0])
    review = vision._segmenter(client, lambda: next(times))
    assert review.segment(None) == 10
    assert review.segment(None) == 7
    with pytest.raises(TimeoutError):
        review.segment(None)
    assert client.timeout_s == 10


def test_history_reports_the_delivered_endpoint_frame(robot):
    capture = robot._backend._capture
    capture.on_delivery([dict(step=1, sim_step=1, images={"cam_left_wrist": True}, endpoint=True)])()
    capture.record({}, {})
    info, images = vision.execute(robot, "show", {"step": 1, "camera": "cam_left_wrist"}, 2)
    assert info["sim_step"] == 1 and images
