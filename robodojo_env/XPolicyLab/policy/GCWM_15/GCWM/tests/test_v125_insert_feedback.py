"""The preview, live record and execution pause must refer to the same guarded action."""

from copy import deepcopy

import numpy as np
import pytest


from .test_insertion_preview import _pose, _register
from .test_release_preview import _open
from .test_robodojo_colour import _insertion_views, _measured_insert_case, _witness_insert
from .test_robodojo_colour import world as _world

world = _world


def _args(entry):
    return dict(target=entry, direction=[0, 0, -1], tip_offset=[0, 0, -.01])


def test_departed_seat_does_not_mask_changed_insert_plan(world, tmp_path):
    robot, scene, _, entry = _register(world, tmp_path)
    robot._lite_mode = True
    args = _args(entry)
    _witness_insert(robot, {"edge": entry})
    assert robot.insert(**args, depth=.012)["reached"]
    assert robot.move_to(np.add(robot.state().right.tcp_pos, [0, 0, .018]), path="line").reached
    step = robot.state().step
    start = scene.step_count
    release = robot.preview_both(**_open(robot))
    assert release["feasible"]
    assert "recovery" not in release

    robot.insert(**args, total_depth_m=.022, preview=True)
    _witness_insert(robot, {"edge": entry})
    assert robot.insert(**args, depth=.022, preview=True)["feasible"]
    robot._backend.toolkit.state.on_delivery([dict(step=step, images={"cam_head": None})])()
    events = []

    def publish(phase, record, context):
        if phase == "end" and record.tool == "preview_insert":
            events.append(deepcopy(record.summary))

    robot._ledger._live_hook = publish
    robot._ledger.set_context(cell=1)
    result = robot.insert(**args, total_depth_m=.023, preview=True)
    assert robot._ledger.motion_pause is None
    assert result["feasible"] and result["predicted_reached"]
    assert len(events) == 1 and events[0]["feasible"]
    assert not {"action_allowed", "recovery", "insert_ready"}.intersection(result)
    assert scene.step_count == start
    assert robot.preview_both(**_open(robot))["feasible"]
    assert robot.insert(**args, depth=.023)["reached"]


def test_insert_missing_first_witness_has_no_previous_depth(world, tmp_path):
    robot, scene, tcp, entry = _register(world, tmp_path)
    robot._lite_mode = True
    start = scene.step_count
    check = robot.insert(**_args(entry), total_depth_m=.012, preview=True)
    move = _pose(tcp - [0, 0, .018])
    for result in (check, robot.preview_both(**move), robot.preview_routes([[move]])["routes"][0]):
        assert "action_allowed" not in result and "recovery" not in result
        assert result["feasible"] and result["predicted_reached"]
    assert scene.step_count == start
    _witness_insert(robot, {"edge": entry})
    assert robot.insert(entry, [0, 0, -1], .012, tip_offset=[0, 0, -.01], preview=True)["feasible"]
    assert robot.insert(**_args(entry), total_depth_m=.012)["reached"]


def test_insert_requires_one_finite_positive_total_depth_before_plan_change(world, tmp_path):
    robot, scene, _, entry = _register(world, tmp_path)
    robot._lite_mode = True
    _witness_insert(robot, {"edge": entry})
    start = scene.step_count
    for invalid in ({}, {"depth": .012, "total_depth_m": .012},
                    {"depth": .012, "total_depth_m": .024},
                    {"total_depth_m": 0}, {"total_depth_m": -.012}, {"total_depth_m": float("nan")},
                    {"total_depth_m": float("inf")}):
        with pytest.raises(ValueError, match="depth"):
            robot.insert(**_args(entry), preview=True, **invalid)
    assert scene.step_count == start
    assert robot.insert(**_args(entry), depth=.012, preview=True)["feasible"]


@pytest.mark.parametrize("paired", [False, True])
def test_total_depth_alias_preserves_measured_insert(world, tmp_path, paired):
    robot, _, _, tips, entries, args = _measured_insert_case(world, tmp_path, paired=paired)
    robot._lite_mode = True
    marks = _insertion_views(robot, tips, entries)
    args.update({"paired_views": marks} if paired else {"views": marks["first"]})
    args["total_depth_m"] = args.pop("depth")
    preview = robot.insert(**args, preview=True)
    assert preview["feasible"] and "recovery" not in preview
    assert robot.insert(**args)["reached"]


def test_changed_measured_stroke_reuses_valid_current_pairs(world, tmp_path):
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=False)
    robot._lite_mode = True
    args.update(views=_insertion_views(robot, tips, entries)["first"], depth=.022)
    start = scene.step_count
    assert robot.insert(**args, preview=True)["feasible"]
    _witness_insert(robot, entries)
    args.pop("depth")
    for depth in (.023, .004, .006, .009, .012, .016, .020, .027, .029, .031):
        result = robot.insert(**args, total_depth_m=depth, preview=True)
        assert result["feasible"] and result["phase"] == "advance"
        assert "recovery" not in result
    assert scene.step_count == start
    assert robot.insert(**args, total_depth_m=.031)["reached"]
