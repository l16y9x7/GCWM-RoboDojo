"""The pre-approach image can suggest a recheck but cannot authorize a grasp."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from GCWM.entry_view import check_waypoint, edge_conflict
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_sight as sight

from . import test_robodojo_colour as colour

precision_pick = colour.precision_pick
world = colour.world


def _target(pitch=30, yaw=45, roll=-15):
    rot = kin.orientation(pitch, yaw, roll)
    tcp = np.array([.15, -.09, .98])
    wrist = SimpleNamespace(tcp_pos=tcp, eef_quat=kin.quat_wxyz(rot),
                            eef_pos=tcp - rot[:, 0] * kin.TCP_OFFSET)
    centre = tcp + .07 * rot[:, 0]
    grasp = dict(contacts=[centre - .016 * rot[:, 1], centre + .016 * rot[:, 1]],
                 width_mm=32., error_mm=2.)
    return wrist, grasp


def _band(wrist, grasp, shift, colour=(140, 50, 30)):
    view = sight.wrist_view([*wrist.eef_pos, *wrist.eef_quat])
    _, c, d = view.project(np.mean(grasp["contacts"], axis=0))
    span = view.fx * grasp["width_mm"] / 1000 / d
    cols = np.arange(view.shape[1])
    image = np.full((*view.shape, 3), 90, dtype=np.uint8)
    image[:, abs(cols - c - span * shift) < span * .5] = colour
    return image


@pytest.mark.parametrize("angles,shift,color", [
    ((0, 0, 0), .5, (0, 0, 0)), ((90, -35, 45), -.5, (210, 210, 210)),
    ((45, 21, 150), .47, (20, 140, 63)), ((12, -8, 60), -.46, (110, 80, 233)),
])
def test_wrist_edge_across_entry_centre_is_advisory(angles, shift, color):
    wrist, g = _target(*angles)
    image = _band(wrist, g, shift, color)
    issue = edge_conflict(wrist, g, 50, image)
    assert issue and len(issue["edge_columns"]) == 2
    assert min(abs(v - issue["projected_center_col"]) for v in issue["edge_columns"]) < 6
    assert not edge_conflict(wrist, g, 50, _band(wrist, g, 0., color))


@pytest.mark.parametrize("case", [
    "wide", "noisy", "weak", "seam", "clipped", "misaligned", "not_a_pinch", "one_edge",
])
def test_ambiguous_or_compatible_image_never_claims_an_offset(case):
    wrist, g = _target()
    image = _band(wrist, g, .5)
    if case == "noisy":
        image = np.random.default_rng(11).integers(0, 255, image.shape, dtype=np.uint8)
    elif case == "weak":
        image = _band(wrist, g, .5, (94, 98, 80))
    elif case == "seam":
        image = _band(wrist, g, 0.)
        image[:, 318:323] = 0
    elif case == "clipped":
        image = image[:100]
    elif case == "misaligned":
        g["contacts"] += np.array([.04, .01, -.03])
    elif case == "not_a_pinch":
        g["surface_mm"] = dict(along=[2, 0, 0], height=10)
    elif case == "one_edge":
        image[:, 321:] = image[:, 322:323]
    assert edge_conflict(wrist, g, 85 if case == "wide" else 50, image) is None


@pytest.mark.parametrize("arm", ["left", "right"])
def test_only_measured_current_endpoint_can_trigger_view_notice(arm):
    wrist, g = _target()
    state = SimpleNamespace(step=5, arm=lambda a: wrist)
    data = BytesIO()
    Image.fromarray(_band(wrist, g, .5)).save(data, format="PNG")
    camera = f"cam_{arm}_wrist"
    cap = SimpleNamespace(index=lambda i: 5, snapshot=lambda s: {camera: data.getvalue()})
    summary = dict(reached=True, step=5, steps_used=2, arms={arm: dict(gap_mm=50.)})
    result = check_waypoint(cap, state, summary, arm, g)
    assert result["camera"] == camera and result["step"] == 5 and "Remeasure" in result["next"]
    for invalid in [dict(arms={}), dict(step=4), dict(blocked=True), dict(truncated=True),
                    dict(steps_used=0), dict(reached=False)]:
        assert check_waypoint(cap, state, dict(summary, **invalid), arm, g) is None
    cap.index = lambda i: 6
    assert check_waypoint(cap, state, summary, arm, g) is None
    cap.index = lambda i: 5
    cap.snapshot = lambda s: {camera: b"unavailable"}
    assert check_waypoint(cap, state, summary, arm, g) is None


def test_staged_view_hint_expires_without_granting_closure(precision_pick, monkeypatch):
    robot, scene, _ = precision_pick
    ledger = robot._ledger
    ledger.memory.declare(["part"])
    milestone = dict(id=1, status="active", target="pick", refs=["O1"])
    ledger.memory.sync_plan(dict(next_id=1, milestones=[milestone]))
    ledger.set_context(cell=1)
    entry = colour._grasp_entry()
    pre = dict(entry, xyz=[.25, -.15, .96])
    del pre["grasp"], entry["gripper"], entry["gap_mm"]
    hold = dict(hold=True)
    route = [dict(left=hold, right=pre), dict(left=hold, right=entry)]
    calls = []

    def report(capture, state, summary, arm, grasp):
        calls.append((arm, state.step, summary["step"], grasp["width_mm"]))
        return dict(arm=arm, step=state.step, next="Check visible edges")

    monkeypatch.setattr("GCWM.entry_view.check_waypoint", report)
    assert robot.preview_routes([route])["next_move"] and not calls
    assert robot.move_both(hold, pre).reached
    assert calls == [("right", 1, 1, 43)]
    assert "Check visible edges" in str(ledger.memory.notice())
    assert robot._grasp_checks["right"].evidence_epoch is None
    assert not robot._contact_evidence and not ledger.memory._holds
    assert robot.move_both(hold, entry).reached
    assert "Check visible edges" not in str(ledger.memory.notice())
    assert len(calls) == 1 and scene.step_count > 0
