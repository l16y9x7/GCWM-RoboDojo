import json
from types import SimpleNamespace

from GCWM.iteration import IterationAudit
from .test_scene_graph import graph


def test_graph_gate_matches_frozen_decision_and_explicit_goals(graph, tmp_path):
    audit = IterationAudit(tmp_path)
    graph.audit = audit
    memory = graph.memory
    action = graph.open("move_both", {}, stateful=True, milestones={"left": 1, "right": 2})
    assert not audit.before_motion(graph, action)
    memory.declare(["pad"])
    assert audit.before_motion(graph, action)
    bad = graph.open("move_both", {}, stateful=True, milestones={"left": 1, "right": 8})
    assert audit.before_motion(graph, bad)
    rows = [json.loads(s) for s in audit.path.read_text("utf8").splitlines()]
    assert [r["kind"] for r in rows] == ["check", "rejected", "rejected"]
    assert not memory.physical_epoch


def test_failed_candidate_is_traced_without_invalidating_other_routes(graph, tmp_path):
    audit = IterationAudit(tmp_path)
    audit.preview(graph, SimpleNamespace(index=1, tool="preview_routes"), {"routes": [
        {"feasible": False, "reason": "blocked"}, {"feasible": True, "predicted_reached": True}
    ]})
    row = json.loads(audit.path.read_text("utf8"))
    assert row["candidates"][0]["reason"] == "blocked" and row["candidates"][1]["feasible"]
    assert not graph.motion_pause


def test_pickup_midroute_does_not_count_as_a_loaded_preview(graph):
    from .test_scene_memory import box

    box(graph, "O1")
    graph.set_context(cell=2)
    route = [
        dict(right=dict(xyz=[0, 0, 1])),
        dict(right=dict(grasp={"width_mm": 30}),
             contact=dict(body="gripper", arm="right", obstacle="O1")),
        dict(right=dict(xyz=[0, 0, 1])),
        dict(right=dict(xyz=[0.1, 0, 1])),
    ]
    graph.memory.pickup_options(1, [route])
    hint = graph.memory.notice()["updates"][0]
    assert "preview_transport" in hint["next"]
    assert "segments[:2]" in hint["unloaded_preview"] and "segments[2:]" in hint["unloaded_preview"]
    assert not graph.memory._holds
    graph.set_context(cell=3)
    graph.memory.pickup_options(1, [route])
    assert graph.memory.notice() is None
