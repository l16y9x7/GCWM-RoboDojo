"""Replay authored shelf collider vertices through the station and recording boundary."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from custom_benchmark.services.shared_worker import Station
from custom_benchmark.simulation import episode
from custom_benchmark.simulation.assembly_record import shelf_record
from custom_benchmark.simulation.native import NativeEpisode
from custom_benchmark.simulation.protocols import PolicyResponse
from custom_benchmark.simulation.shared_native import _Layout
from custom_benchmark.tasks import assembly
from custom_benchmark.tasks.common import part_vertices


TASK = "assemble_two_level_shelf"


def _scene(opening, yaw=0, scale=1):
    spec = assembly.build_task(TASK, 0, 1)
    # Simulate a separately deployed collision asset without touching the source spec.
    base = spec.objects["base"]["parts"]
    for i, (x, y) in enumerate(spec.metadata["sockets"]):
        ring = assembly._ring((.044, .044), (opening, opening), .018, .032, assembly.BLUE)
        for b in ring:
            b["position"][:2] = np.array(b["position"][:2]) + [x, y]
        base[1+i*4:5+i*4] = ring
    frame = np.eye(4)
    frame[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    frame[:3, :3] *= scale
    frame[3, :3] = [12.5, -1.4, .77]
    roots = {}
    for label, obj in spec.objects.items():
        meshes = [NS(HasAPI=lambda _: False)]  # Combined visual mesh.
        for index, part in enumerate(obj["parts"]):
            points = part_vertices(part).astype(np.float32)
            meshes.append(NS(world=frame, HasAPI=lambda _: True, IsA=lambda _: True,
                             GetName=lambda i=index: f"Part{i:03d}",
                             GetCollisionEnabledAttr=lambda: NS(Get=lambda: True),
                             GetApproximationAttr=lambda: NS(Get=lambda: "convexHull"),
                             GetPointsAttr=lambda p=points: NS(Get=lambda: p)))
        roots[label] = NS(world=frame, meshes=meshes)
    return NS(GetPrimAtPath=roots.__getitem__)


@pytest.fixture
def layout(monkeypatch):
    # No Kit installation required. Stage keys deliberately have the same object labels.
    usd = NS(PrimRange=lambda root: root.meshes)
    geom = NS(XformCache=lambda: NS(GetLocalToWorldTransform=lambda p: p.world),
              Mesh=lambda p: p, GetStageMetersPerUnit=lambda stage: 1)
    physics = NS(CollisionAPI=lambda p: p, MeshCollisionAPI=lambda p: p)
    monkeypatch.setitem(sys.modules, "pxr", NS(Usd=usd, UsdGeom=geom, UsdPhysics=physics))
    stages = [_scene(.022), _scene(.024), _scene(.022, yaw=.4), _scene(.022, scale=1.5)]
    manager = NS(get_instance_name=lambda slot, label: (slot, label),
                 get_scene_object=lambda slot, name: NS(stage=stages[slot], usd_prim_path=name[1]))
    return lambda slot: _Layout(manager, slot)


def test_record_uses_live_slot_not_source_dimensions(layout):
    first, second, rotated, scaled = [shelf_record(layout(i)) for i in range(4)]
    assert first["socket_clearance_mm"] == 2
    assert second["socket_clearance_mm"] == 4
    assert scaled["socket_clearance_mm"] == 3
    assert first == rotated
    assert first["assembly_geometry_revision"] != second["assembly_geometry_revision"]
    assert second["task_source_sha256"] == hashlib.sha256(Path(assembly.__file__).read_bytes()).hexdigest()


@pytest.mark.parametrize("issue", ["missing", "disabled", "approximation", "inconsistent"])
def test_partial_geometry_cannot_claim_nominal_clearance(layout, issue):
    current = layout(1)
    obj = current.get_scene_object(0, current.get_instance_name(0, "post_2"))
    parts = obj.stage.GetPrimAtPath("post_2").meshes
    if issue == "missing":
        parts.clear()
    elif issue == "disabled":
        parts[1].GetCollisionEnabledAttr = lambda: NS(Get=lambda: False)
    elif issue == "approximation":
        parts[1].GetApproximationAttr = lambda: NS(Get=lambda: "boundingSphere")
    else:
        parts[1].GetPointsAttr().Get()[:, 0] *= 1.1
    assert shelf_record(current)["socket_clearance_mm"] is None


@pytest.mark.parametrize("available", [True, False])
def test_result_manifest_and_policy_boundary(layout, tmp_path, available):
    path = tmp_path / f"Eval_Layout/CustomBenchmark/arx_x5/0/{TASK}_1.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    config = episode.EpisodeConfig(tmp_path, path, tmp_path / "out", task_id=TASK, record_video=False)
    native = NativeEpisode.__new__(NativeEpisode)
    if not available:
        native.shelf_record = Mock(side_effect=AttributeError("older station"))
    native.env = NS(scene_manager=NS(layout_manager=layout(1)))
    native.actions_executed = 0
    native.close = lambda: None
    native.physics_time = lambda: 0.
    native.diagnostics = lambda: dict(success=False, score=0)
    native.observation = lambda: {"vision": {name: {"color": np.zeros((6, 6, 3), np.uint8)}
                                            for name in ["cam_head", "cam_left_wrist", "cam_right_wrist"]}}
    owner = NS(call=lambda action: action(), active=1)
    shared = NS(proof=lambda _: {"assets_root": str(tmp_path)},
                acquire=lambda *_: (Station(owner, native), 0.0))
    policy = Mock(probe_kind=None)
    policy.get_action.return_value = PolicyResponse("done")
    result = episode.run_episode(config, policy, shared=shared)
    assert result["reason"] == "policy_done_before_environment_success"
    expected = shelf_record(layout(1))
    if available:
        assert expected["socket_clearance_mm"] == 4
    else:
        expected = dict.fromkeys(expected)
    for filename in ("result.json", "runtime_manifest.json"):
        saved = json.loads((config.output_dir / filename).read_text(encoding="utf-8"))
        assert {k: saved[k] for k in expected} == expected
    for callback in (policy.prepare_case, policy.update_obs, policy.on_trial_end):
        assert expected.keys().isdisjoint(callback.call_args.args[0])
