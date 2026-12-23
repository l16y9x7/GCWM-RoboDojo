"""Episode-local geometry supplied by the policy from its own observations."""

import math
from copy import deepcopy

import numpy as np


def _arm(value):
    if value not in ("left", "right"):
        raise ValueError("arm must be left or right")
    return value


def _name(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("expected a non-empty object name without surrounding whitespace")
    return value


def _vector(value, key):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or (key == "size" and min(v) <= 0):
        raise ValueError(f"{key} must have three finite coordinates, with positive box sizes")
    return v.tolist()


def _yaw(value):
    angle = float(value)
    if not math.isfinite(angle):
        raise ValueError("yaw_deg must be finite")
    return angle


def uses_local_geometry(box):
    """True if a single solid, world-aligned box would change the collision shape."""
    return "parts" in box or "yaw_deg" in box or "axes" in box


def box_axes(box):
    """Columns are the box axes in its parent frame (world for an obstacle)."""
    if "axes" in box:
        return np.asarray(box["axes"], dtype=float)
    angle = math.radians(box.get("yaw_deg", 0.))
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def world_size(box):
    """Unpadded full lengths of the outer world AABB, never the contact shape."""
    return np.abs(box_axes(box)) @ box["size"]


def solids(box, *, padded=True):
    """Return physical boxes only. A composite's outer bound is empty between parts."""
    margin = box.get("margin", 0.) if padded else 0.
    center = np.asarray(box["center"])
    axes = box_axes(box)
    result = []
    for index, piece in enumerate(box.get("parts") or [box]):
        pose = np.eye(4)
        if piece is box:
            pose[:3, :3], pose[:3, 3] = axes, center
            index = None
        else:
            pose[:3, :3] = axes @ box_axes(piece)
            pose[:3, 3] = center + axes @ piece["center"]
        half = np.array([piece["size"]]) / 2 + margin
        result.append((index, pose, (np.zeros((1, 3)), half)))
    return tuple(result)


def _box(size, margin, *, parts=None):
    margin = float(margin)
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and non-negative")
    box = dict(size=_vector(size, "size"), margin=margin)
    if parts is not None:
        if not isinstance(parts, (list, tuple)) or not parts:
            raise ValueError("parts must be a non-empty list of local boxes")
        box["parts"] = []
        for i, spec in enumerate(parts):
            if not isinstance(spec, dict) or set(spec) - {"yaw_deg"} != {"center", "size"}:
                raise ValueError(f"parts[{i}] needs local center, size and optional yaw_deg")
            piece = dict(center=_vector(spec["center"], "center"), size=_vector(spec["size"], "size"))
            if yaw := _yaw(spec.get("yaw_deg", 0.)):
                piece["yaw_deg"] = yaw
            if np.any(np.abs(piece["center"]) + world_size(piece) / 2 > np.asarray(size, float) / 2 + 1e-9):
                raise ValueError(f"parts[{i}] extends outside the parent size")
            box["parts"].append(piece)
    return box


def payload_axes(value):
    """Columns are the three unit box axes expressed in the TCP frame."""
    message = "payload axes must be a finite 3x3 proper rotation matrix"
    try:
        axes = np.asarray(value)
        if axes.shape != (3, 3) or axes.dtype.kind not in "iuf":
            raise ValueError(message)
        axes = axes.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if (not np.isfinite(axes).all() or np.max(np.abs(axes)) > 1.0000001
            or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-7, rtol=0)
            or np.linalg.det(axes) <= 0):
        raise ValueError(message)
    return axes


def update_scene(scene, op, **kwargs):
    """Mutate only the caller's registry. Return an independent JSON-safe snapshot."""
    obstacles = scene.setdefault("obstacles", {})
    payloads = scene.setdefault("payloads", {})
    if op == "protect":
        name = _name(kwargs.pop("name", None))
        if name in ("table", "left_payload", "right_payload"):
            raise ValueError(f"{name!r} is a reserved obstacle name")
        center = _vector(kwargs.pop("center", None), "center")
        yaw = _yaw(kwargs.pop("yaw_deg", 0.))
        kwargs.setdefault("margin", .01)
        obstacles[name] = dict(center=center, **_box(**kwargs))
        if yaw:
            obstacles[name]["yaw_deg"] = yaw
    elif op == "payload":
        arm = _arm(kwargs.pop("arm", None))
        offset = _vector(kwargs.pop("offset", [0, 0, 0]), "offset")
        orientation = {}
        if "axes" in kwargs:
            orientation["axes"] = payload_axes(kwargs.pop("axes")).tolist()
        kwargs.setdefault("margin", 0.)
        payloads[arm] = dict(offset=offset, **orientation, **_box(**kwargs))
    elif op == "unprotect" and set(kwargs) == {"name"}:
        name = _name(kwargs["name"])
        if name not in obstacles:
            raise ValueError(f"unknown protected object {name!r}")
        del obstacles[name]
    elif op == "clear_payload" and set(kwargs) == {"arm"}:
        payloads.pop(_arm(kwargs["arm"]), None)
    elif op != "scene" or kwargs:
        raise ValueError(f"invalid scene operation or arguments for {op!r}")
    return deepcopy(scene)


def contact_fields(contact):
    """Parse public contact fields independently of a live collision scene."""
    if not isinstance(contact, dict) or set(contact) - {"part"} != {"arm", "body", "obstacle", "start"}:
        raise ValueError("contact requires arm, body, obstacle and start")
    arm, body = _arm(contact["arm"]), contact["body"]
    name = _name(contact["obstacle"])
    if body not in ("gripper", "payload"):
        raise ValueError("contact body must be gripper or payload")
    return arm, body, name


def contact_start(contact):
    start = float(contact["start"])
    if not 0 <= start <= 1:
        raise ValueError("contact start must be a fraction in [0, 1]")
    return start


def validate_contact(scene, contact):
    """A single motion may touch one named object with one specific body."""
    if contact is None:
        return None
    arm, body, name = contact_fields(contact)
    if body == "payload" and arm not in (scene or {}).get("payloads", {}):
        raise ValueError(f"no payload registered for {arm}")
    if name == "table":
        if body != "payload":
            raise ValueError("only a payload may touch the table")
    elif name in ("left_payload", "right_payload"):
        giver = name.split("_")[0]
        if body != "gripper" or arm == giver or giver not in (scene or {}).get("payloads", {}):
            raise ValueError("handoff requires the opposite gripper and a registered payload")
    elif name not in (scene or {}).get("obstacles", {}):
        raise ValueError(f"unknown protected object {name!r}")
    elif scene["obstacles"][name].get("memory_guard"):
        raise ValueError("Reconcile the measured position and protection before contact")
    start = contact_start(contact)
    result = dict(arm=arm, body=body, obstacle=name, start=start)
    if "part" in contact:
        target = (scene["payloads"][giver] if name in ("left_payload", "right_payload")
                  else (scene or {}).get("obstacles", {}).get(name, {}))
        part = contact["part"]
        if type(part) is not int or not 0 <= part < len(target.get("parts", ())):
            raise ValueError("contact part must index a component of the named obstacle, starting at 0")
        result["part"] = part
    return result
