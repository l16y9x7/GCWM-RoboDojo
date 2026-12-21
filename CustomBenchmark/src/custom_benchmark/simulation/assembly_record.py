"""Private shelf geometry evidence from the station's live USD collision meshes."""
import hashlib
import json
import logging

import numpy as np


def _collision_boxes(obj):
    """Read the ordered PartNNN boxes emitted by tools/build_remaining_assets.py.

    Strip world pose, preserve physical scale, and quantize to micrometres so
    changing a station or yaw does not change the geometry digest.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    root = obj.stage.GetPrimAtPath(obj.usd_prim_path)
    cache = UsdGeom.XformCache()
    world = np.asarray(cache.GetLocalToWorldTransform(root))
    basis = world[:3, :3]
    scale = np.linalg.norm(basis, axis=1)
    if not np.allclose(basis @ basis.T, np.diag(scale**2), atol=1e-6):
        raise ValueError("Sheared object frame")
    to_object = np.linalg.inv(world)
    units = scale * UsdGeom.GetStageMetersPerUnit(obj.stage) * 1e6
    boxes = {}
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        name = prim.GetName()
        if (name in boxes or not prim.IsA(UsdGeom.Mesh)
                or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull"):
            raise ValueError("Unexpected shelf collider")
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        # USD transforms use row vectors.
        local = np.asarray(cache.GetLocalToWorldTransform(prim)) @ to_object
        xyz = (points @ local[:3, :3] + local[3, :3]) * units
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid collider vertices")
        xyz = np.unique(np.rint(xyz).astype(np.int64), axis=0)
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        if len(xyz) != 8 or not ((xyz == lo) | (xyz == hi)).all():
            raise ValueError("Expected an axis-aligned box in the object frame")
        boxes[name] = [lo.tolist(), hi.tolist()]
    if not boxes:
        raise ValueError("Missing shelf colliders")
    return [boxes[f"Part{i:03d}"] for i in range(len(boxes))]


def _clearance_mm(boxes):
    """Return total width difference, requiring agreement across sockets and posts."""
    # _build_shelf emits the floor then four _ring groups, each in -X,+X,-Y,+Y order.
    base = np.asarray(boxes["base"])
    if base.shape != (17, 2, 3):
        return None
    rings = base[1:].reshape(4, 4, 2, 3)
    openings = []
    for left, right, front, back in rings:
        x = [left[1, 0], right[0, 0]]
        y = [front[1, 1], back[0, 1]]
        if not (x[0] < x[1] and np.array_equal(front[:, 0], x) and np.array_equal(back[:, 0], x)
                and np.array_equal(left[:, 1], right[:, 1])
                and left[0, 1] == front[0, 1] < y[0] < y[1] < back[1, 1] == left[1, 1]):
            return None
        openings.extend((x[1] - x[0], y[1] - y[0]))
    widths = []
    for i in range(4):
        post = np.asarray(boxes[f"post_{i}"])
        if post.shape != (3, 2, 3):
            return None
        peg = post[np.argmin(post[:, 0, 2])]
        widths.extend(peg[1, :2] - peg[0, :2])
    if len(set(openings)) != 1 or len(set(widths)) != 1:
        return None
    return float(openings[0] - widths[0]) / 1000


def shelf_record(layout):
    from ..tasks.assembly import TASK_SOURCE_SHA256

    record = {"task_source_sha256": TASK_SOURCE_SHA256, "assembly_geometry_revision": None,
              "socket_clearance_mm": None}
    try:
        boxes = {}
        for label in ("base", "upper_panel", "post_0", "post_1", "post_2", "post_3"):
            # Shared _Layout translates logical index zero to the current physical slot.
            name = layout.get_instance_name(0, label)
            boxes[label] = _collision_boxes(layout.get_scene_object(0, name))
        payload = json.dumps(boxes, sort_keys=True, separators=(",", ":")).encode()
        record["assembly_geometry_revision"] = "sha256:" + hashlib.sha256(payload).hexdigest()
        record["socket_clearance_mm"] = _clearance_mm(boxes)
    except Exception as exc:
        # Evidence is optional. The nominal Python spec cannot prove the deployed geometry.
        logging.getLogger(__name__).warning("Shelf geometry unavailable: %s", exc)
    return record
