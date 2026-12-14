"""Predicted contact regions are illustrations, never additional contact evidence."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from GCWM import views
from GCWM.arms import ArmToolkit
from GCWM.contact_evidence import ContactWitness
from GCWM.hosts import robodojo_sight as sight

from .test_robodojo_colour import world  # noqa: F401
from .test_travel_contact import _check, _guided


def _cell(robot, arm, purpose, point, *, delta=0):
    step = robot.state().step
    robot._backend._capture.on_delivery([dict(step=step, images={"cam_head": None})])()
    mark = robot.project(point, "cam_head").tolist()
    return (f"robo.contact_check('{arm}', '{purpose}', step={step + delta}, "
            f"camera='cam_head', edges={{'stop': {mark!r}}})")


def _guides(reply):
    return [s for s in reply.result.get("images", ()) if s.startswith("contact_guide_")]


@pytest.mark.parametrize("arm,purpose", [("left", "release"), ("right", "insert")])
def test_wrong_mark_gets_one_delivered_guide_without_authorizing_contact(world, tmp_path, arm, purpose):
    robot, args, points = _guided(world, tmp_path, arm)
    if purpose == "insert":
        assert robot.insert(**dict(args, depth=.077), preview=True)["feasible"]
    tools = ArmToolkit(robot, workspace=tmp_path, images="on-sim-step", feedback="pure")
    code = _cell(robot, arm, purpose, points["front"])
    step = robot.state().step
    original = robot.image("cam_head", step=step).copy()
    before = world[0].step_count
    reply = tools.execute_tool("python", {"code": code})
    assert reply.result["motion_pause"]["action"] == "contact_check", reply.result
    assert "F = leading" in reply.result["contact_guide"] and "S = support" in reply.result["contact_guide"]
    label, = _guides(reply)
    idx = reply.result["images"].index(label)
    assert reply.image_cameras[idx] == "cam_head"
    annotated = np.asarray(Image.open(io.BytesIO(reply.images[idx])))
    assert annotated.shape == original.shape and np.any(original != annotated)
    assert not reply.review_images and label not in reply.overview_sources.values()
    assert robot._contact_evidence.get((arm, purpose)) is None
    # A filtered picture may be offered again. Only successful delivery deduplicates.
    retry = tools.execute_tool("python", {"code": code})
    assert _guides(retry) == [label]
    retry.on_sent[label]()
    assert robot._backend._capture.delivered_endpoint_cameras(step) == {"cam_head"}
    again = tools.execute_tool("python", {"code": code})
    assert not _guides(again) and "earlier" in again.result["contact_guide"]
    assert "motion_pause" in again.result and robot._contact_evidence.get((arm, purpose)) is None
    assert np.array_equal(original, robot.image("cam_head", step=step))
    assert world[0].step_count == before
    assert _check(robot, arm, purpose, points) == "ready"
    assert robot._contact_evidence[arm, purpose].guide is None


@pytest.mark.parametrize("case", ["disabled", "stale", "moved", "no_marks", "valid", "renderer"])
def test_guide_never_changes_the_contact_decision(world, tmp_path, monkeypatch, case):
    arm = "left"
    robot, args, points = _guided(world, tmp_path, arm)
    if case == "moved":
        wrist = robot.state().left
        assert robot.move_to(np.add(wrist.tcp_pos, [0, 0, .013]), arm=arm, path="line").reached
    if case == "renderer":
        def broken(*args):
            raise OSError("injected image failure")
        monkeypatch.setattr(views, "contact_guide", broken)
    tools = ArmToolkit(robot, workspace=tmp_path, images=case != "disabled", feedback="pure")
    code = _cell(robot, arm, "release", args["target"] if case == "valid" else points["front"],
                 delta=-1 if case == "stale" else 0)
    if case == "no_marks":
        code = code.split("edges=")[0] + "edges={})"
    before = world[0].step_count
    reply = tools.execute_tool("python", {"code": code})
    assert not _guides(reply) and "contact_guide" not in reply.result
    assert ("motion_pause" in reply.result) is (case != "valid"), reply.result
    assert (robot._contact_evidence.get((arm, "release")) is None) is (case != "valid")
    if case == "moved":
        assert "left the seated position" in reply.result["motion_pause"]["reason"]
    if case == "renderer":
        assert "injected image failure" in str(reply.result["image_warnings"])
    assert world[0].step_count == before


def test_named_guide_refers_only_to_the_failed_pair():
    view = sight.head_view()
    first, second = (0., -.1, .85), (.08, -.1, .85)
    marks = {k: view.project(first)[:2] for k in ("a", "b")}
    witness = ContactWitness(1, (), dict.fromkeys(marks, view), marks, guide={})
    assert witness.check_named(("a", "b"), ((first, .002), (second, .002)))
    assert witness.guide == dict(entry=second, label="b")


def test_guide_requires_delivered_in_frame_distinct_features():
    calls = []
    rgb = np.zeros((100, 120, 3), dtype=np.uint8)
    view = SimpleNamespace(shape=rgb.shape[:2], project=lambda p: p)
    def camera(name, step):
        calls.append(name)
        return view
    robot = SimpleNamespace(_view=camera, image=lambda name, step: rgb)
    a, b = (25, 25, 1), (70, 70, 1)
    def regions(entry, front=a, support=b, grip=a):
        return views.contact_regions(robot, 2, {"cam_right_wrist"},
                                     dict(entry=entry, front=front, support=support), [grip])
    assert regions(a, grip=(110, 25, 1)) is None
    assert regions((1, 1, -1), support=(1, 120, 1)) is None
    assert regions((-1, 25, 1), support=(28, 29, 1)) is None
    assert [p[0] for p in regions(a, support=(1, 120, 1))[1]] == ["E"]
    assert [p[0] for p in regions((120, 25, 1))[1]] == ["F", "S"]
    assert set(calls) == {"cam_right_wrist"}


def test_guide_prefers_edges_over_blank_magnified_projection():
    a, b, c = (15, 15, 1), (25, 15, 1), (35, 15, 1)
    rgb = np.zeros((100, 120, 3), dtype=np.uint8)
    rgb[:, 16:] = 180
    def camera(name, step):
        return SimpleNamespace(shape=rgb.shape[:2],
                               project=lambda p: (p[0] * (1 if name == "cam_head" else 2), *p[1:]))
    robot = SimpleNamespace(_view=camera, image=lambda name, step: rgb if name == "cam_head" else rgb*0)
    selected = views.contact_regions(robot, 2, {"cam_head", "cam_left_wrist"},
                                     dict(entry=a, front=b, support=c), [a])
    assert selected[0] == "cam_head"
    guide = np.asarray(Image.open(io.BytesIO(views.contact_guide(selected[2], selected[1]))))
    assert all(np.array_equal(guide[i, j], rgb[i, j]) for i, j, _ in (a, b, c))
