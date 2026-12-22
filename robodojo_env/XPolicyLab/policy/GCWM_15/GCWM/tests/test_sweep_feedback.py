"""Only describe an actual ordered one-axis boundary in one cell."""

from copy import deepcopy

import pytest

from GCWM.preview_diagnosis import collect, summarize

from .test_lite_candidate_feedback import session


def sweep(side="right", axis=0, sign=1):
    peer = "left" if side == "right" else "right"
    samples = []
    for i in range(4):
        xyz = [-0.1, 0.2, 0.9]
        xyz[axis] += sign * 0.005 * i
        pair = {side: dict(xyz=xyz, pitch=30, yaw=4, roll=20, path="line"), peer: dict(hold=True)}
        reply = (
            dict(feasible=True, predicted_reached=True)
            if i < 2
            else dict(feasible=False, predicted_reached=False, reason="out of reach")
        )
        samples.append((pair, reply))
    return samples


def summary(samples):
    return summarize([collect("preview_both", pair, [reply])[0] for pair, reply in samples])


@pytest.mark.parametrize(
    ("arm", "axis", "direction"),
    [
        ("right", 0, 1),
        ("left", 1, -1),
        ("left", 2, -1),
    ],
)
def test_ordered_axis_sweep_reports_neighboring_samples(arm, axis, direction):
    rows = sweep(arm, axis, direction)
    before = deepcopy(rows)
    report = summary(rows)
    assert rows == before and report["failure_counts"] == {"unreachable": 2}
    note = report["next"]
    assert f"{arm} TCP {'xyz'[axis]}" in note
    assert "out of reach" in note and "do not verify the endpoint" in note
    assert all(f"{pair[arm]['xyz'][axis]:.6f}" in note for pair, _ in rows[1:3])


@pytest.mark.parametrize(
    "change",
    [
        "pose",
        "path",
        "second_axis",
        "partner",
        "contact",
        "reverse",
        "repeat",
        "different_result_order",
        "unknown",
        "two_samples",
        "tolerance",
    ],
)
def test_mixed_motion_is_not_a_single_reach_boundary(change):
    rows = sweep()
    pair, outcome = rows[-1]
    if change == "pose":
        pair["right"]["roll"] += 1
    if change == "path":
        pair["right"]["path"] = "auto"
    if change == "second_axis":
        pair["right"]["xyz"][2] += 0.001
    if change == "partner":
        pair["left"] = dict(xyz=[0.0, 0.2, 0.85])
    if change == "contact":
        pair["contact"] = dict(arm="right", obstacle="fixture", body="gripper")
    if change == "reverse":
        rows[2], rows[3] = rows[3], rows[2]
    if change == "repeat":
        rows[-1] = rows[-2]
    if change == "different_result_order":
        outcome.update(feasible=True, predicted_reached=True)
    if change == "unknown":
        rows[2][1].clear()
    if change == "two_samples":
        rows = rows[1:3]
    if change == "tolerance":
        pair["right"]["position_tol_mm"] = 2
    assert "Last passing" not in summary(rows)["next"]


def test_default_lite_reply_shows_boundary_without_motion(tmp_path):
    tools, backend = session(tmp_path)
    code = """for x in (-.3,-.2,.1,.2):
 print(robo.preview_both(dict(hold=True),dict(xyz=[x,-.1,.85]))['feasible'])"""
    reply = tools.execute_tool("python", {"code": code}).result
    info = reply["preview_summary"]
    assert info["passed"] == 2 and info["checked"] == 4
    assert "-0.200000" in info["next"] and "0.100000" in info["next"]
    assert "fingers overlap fixture" in info["next"] and not backend.moves
