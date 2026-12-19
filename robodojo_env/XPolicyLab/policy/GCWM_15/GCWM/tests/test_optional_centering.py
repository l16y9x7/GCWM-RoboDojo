"""Optional centering suggestions do not grant or revoke an insertion stroke."""
import numpy as np
import pytest

from GCWM.geometry import project
from GCWM.rigid_fit import lateral_draft
from .test_rigid_fit import _cell, _lite_tools, station


@pytest.mark.parametrize("arm", ["left", "right"])
def test_optional_centering_preserves_original_verdict(station, tmp_path, arm):
    robot, _, env = station
    tools = _lite_tools(robot, tmp_path, arm)
    axis = [.6, -.8, 0.]
    start = np.array(robot.state().arm(arm).tcp_pos)
    target = start + .013 * np.array(axis) + [0, 0, .003]
    code = (f"j=robo.insert({target.tolist()}, {axis}, total_depth_m=.002, "
            f"arm='{arm}', preview=True, tip_offset=[0.,0.,0.], tolerance=.02)")
    out = _cell(tools, code)
    result = tools._globals["j"]
    hint = out["fit_candidate"]
    assert hint["within_tolerance"] and hint["geometry_only"]
    assert result["geometry_feasible"] and not result["feasible"] and not result["action_allowed"]
    assert "next_move" not in result and not env.step_count
    assert hint["max_error_mm"] < 1
    np.testing.assert_allclose(hint["next_move"][arm]["xyz"], start + [0, 0, .003], atol=1.e-5)
    assert "contact" not in hint["next_move"]
    assert "fit_candidate" not in _cell(tools, code)
    assert tools._globals["j"]["feasible"] == result["feasible"]


@pytest.mark.parametrize("kind", ["implicit", "in_contact", "large", "noise", "tiny", "blocked",
                                  "stale", "axial", "inconsistent"])
def test_optional_centering_requires_resolved_local_offset(kind):
    args = dict(arm="left", entry_xyz=[0., 0., .8], direction=[0., 0., -1.], tolerance=.055)
    shift = {"large": .042, "tiny": .001}.get(kind, .006)
    gap = {"in_contact": -.001, "axial": .012, "large": .2}.get(kind, .025)
    result = dict(feasible=True, predicted_reached=True, steps_used=0, blocked=kind == "blocked",
                  truncated=kind == "stale", estimated_depth=-gap, lateral_error=shift,
                  estimated_tip_xyz=[shift, .003 if kind == "inconsistent" else 0., .8+gap])
    noise = {"implicit": None, "noise": .007}.get(kind, .0001)
    assert lateral_draft(args, result, tip_error=noise) is None


def test_optional_centering_suppresses_no_improvement(station, tmp_path, monkeypatch):
    robot, _, env = station
    tools = _lite_tools(robot, tmp_path)
    start = np.array(robot.state().right.tcp_pos)
    target = start + [.0078, -.0104, .003]
    preview = robot._checked_preview
    probes = []

    def no_op(tool, *args, **kwargs):
        if tool == "preview_both":
            probes.append(tool)
            return dict(feasible=True, predicted_reached=True,
                        final_joints=dict(right=robot.state().right.joints))
        return preview(tool, *args, **kwargs)

    monkeypatch.setattr(robot, "_checked_preview", no_op)
    code = (f"j=robo.insert({target.tolist()}, [.6,-.8,0.], total_depth_m=.002, "
            "arm='right', preview=True, tip_offset=[0.,0.,0.], tolerance=.02)")
    assert "fit_candidate" not in _cell(tools, code)
    assert probes == ["preview_both"] and env.step_count == 0


def test_optional_centering_from_independent_marks(station, tmp_path):
    robot, host, env = station
    env.grip["left"] = .5
    tools = _lite_tools(robot, tmp_path, "left")
    tip = np.array([-.18, 0., .85])
    entry = tip + [.0078, -.0104, .003]
    views = {cam: project(robot._view(cam, -1), [tip, entry]).tolist()
             for cam in ("cam_head", "cam_left_wrist")}
    host.state.on_delivery([dict(step=0, images=dict.fromkeys(views))])()
    assert robot.held_tip("left", {c: v[0] for c, v in views.items()}, step=0)["status"] == "measured"
    code = (f"j=robo.insert({entry.tolist()}, arm='left', direction=[.6,-.8,0.], depth=.002, "
            f"tolerance=.02, views={views!r}, step=0, pixel_error_px=.1, preview=True)")
    out = _cell(tools, code)
    result = tools._globals["j"]
    assert result["phase"] == "advance" and result["feasible"], result
    assert "next_move" not in result
    assert out["fit_candidate"]["within_tolerance"]
    assert out["fit_candidate"]["point_error_mm"] > 0.
    assert not env.step_count
