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


def _box(size, margin):
    margin = float(margin)
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and non-negative")
    return dict(size=_vector(size, "size"), margin=margin)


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
        kwargs.setdefault("margin", .01)
        obstacles[name] = dict(center=center, **_box(**kwargs))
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


def validate_contact(scene, contact):
    """A single motion may touch one named object with one specific body."""
    if contact is None:
        return None
    if not isinstance(contact, dict) or set(contact) != {"arm", "body", "obstacle", "start"}:
        raise ValueError("contact requires arm, body, obstacle and start")
    arm, body = _arm(contact["arm"]), contact["body"]
    name = _name(contact["obstacle"])
    if body not in ("gripper", "payload"):
        raise ValueError("contact body must be gripper or payload")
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
    start = float(contact["start"])
    if not 0 <= start <= 1:
        raise ValueError("contact start must be a fraction in [0, 1]")
    return dict(arm=arm, body=body, obstacle=name, start=start)
