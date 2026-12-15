"""A clearer view can resolve an unknown direction without moving the object."""

import pytest

from .test_scene_graph import graph as _graph
from .test_scene_memory import box, call, close, measure

graph = _graph
HEAD = "cam_head"
WRIST = "cam_right_wrist"


def test_new_wrist_direction_preserves_fresh_proxy_after_unclear_head_view(graph):
    memory = graph.memory
    graph.set_context(cell=62)
    first = memory.observe(
        "O3", evidence=HEAD, visibility="visible", orientation="unclear", uncertain=True
    )
    call(graph, "wait", {}, dict(step=28), n=1)
    graph.set_context(cell=64)
    call(
        graph,
        "scene",
        dict(
            op="protect", name="O3", margin=0.001,
            center=[-0.018867474031441504, -0.22992227675505894, 0.7919691757900904],
            size=[0.053, 0.053, 0.05393835158018068],
        ),
    )
    before = memory.read("O3")["facts"]["proxy/O3"]
    result = memory.observe("O3", evidence=WRIST, orientation="upright")
    assert not result["conflicts"] and not result["invalidated"]
    assert not memory.pose_risk(2)
    facts = memory.read("O3")["facts"]
    assert facts["proxy/O3"] == before and before["status"] == "estimated"
    assert facts["visual/O3/orientation"]["value"] == "upright"
    old = memory.read("O3", first["snapshot_id"])["facts"]["visual/O3/orientation"]
    assert old["status"] == "uncertain" and old["value"] == "unclear"


@pytest.mark.parametrize("uncertain", [True, False])
def test_uncertain_concrete_direction_still_counts_on_either_side(graph, uncertain):
    memory = graph.memory
    memory.observe("O3", evidence=HEAD, orientation="tilted", uncertain=uncertain)
    box(graph, "O3")
    result = memory.observe("O3", evidence=WRIST, orientation="upright", uncertain=not uncertain)
    assert result["conflicts"] == ["orientation"]
    assert memory.pose_risk(2)["entity"] == "O3"
    assert memory.read("O3")["facts"]["proxy/O3"]["status"] == "needs_review"


@pytest.mark.parametrize("direction,conflict", [("FACE_UP", False), ("face_down", True)])
def test_unknown_views_do_not_erase_the_last_concrete_direction(graph, direction, conflict):
    memory = graph.memory
    memory.observe("O3", evidence=HEAD, orientation="face-up")
    measure(graph, "O3")
    for value in ("unknown", "UNCLEAR"):
        assert not memory.observe("O3", evidence=HEAD, orientation=value)["conflicts"]
    result = memory.observe("O3", evidence=WRIST, orientation=direction)
    assert result["conflicts"] == (["orientation"] if conflict else [])
    assert result["invalidated"] == (["position"] if conflict else [])
    assert bool(memory.pose_risk(2)) == conflict
    memory.observe("O3", evidence=HEAD, orientation="unknown")
    assert bool(memory.pose_risk(2)) == conflict


def test_unknown_does_not_restore_pre_motion_direction(graph):
    memory = graph.memory
    memory.observe("O3", evidence=HEAD, orientation="face_up")
    box(graph, "O3")
    close(graph, name="O3")
    assert memory.read("O3")["facts"]["visual/O3/orientation"]["status"] == "needs_review"
    memory.observe("O3", evidence=HEAD, orientation="unknown")
    assert not memory.observe("O3", evidence=WRIST, orientation="face_down")["conflicts"]


def test_explicit_change_still_invalidates_geometry_on_refinement(graph):
    memory = graph.memory
    memory.observe("O3", evidence=HEAD, orientation="unknown")
    box(graph, "O3")
    measure(graph, "O3")
    call(graph, "wait", {}, dict(step=1), n=1)
    result = memory.observe("O3", evidence=WRIST, orientation="upright", changed=True)
    assert result["invalidated"] == ["position"]
    assert memory.read("O3")["facts"]["proxy/O3"]["status"] == "needs_review"


@pytest.mark.parametrize("relation", [("on", "O2"), ("near", "O1")])
def test_direction_refinement_does_not_mask_relation_conflict(graph, relation):
    memory = graph.memory
    memory.observe("O3", evidence=HEAD, orientation="unknown", relation=("on", "O1"))
    box(graph, "O3")
    result = memory.observe("O3", evidence=WRIST, orientation="upright", relation=relation)
    assert result["conflicts"] == ["relation"]
    assert memory.read("O3")["facts"]["proxy/O3"]["status"] == "needs_review"
