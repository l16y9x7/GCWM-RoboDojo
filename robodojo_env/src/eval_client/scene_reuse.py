"""Compare saved layouts without importing Isaac. Used by the host and the GPU worker."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque


FIXTURES = {"Light", "Ground", "Room", "Table", "Background"}
# Other wrappers can contain moving child bodies, joint drives or particles
# whose complete state cannot be restored with a root pose and velocity.
POSE_OBJECTS = ("Rigid", "Geometry")
POSE_FIELDS = {"default_pos", "default_ori"}
# Sampling and reward metadata are attached to the existing instance records.
RECORD_STATE = POSE_FIELDS | {"label", "group", "xlim", "ylim", "zlim", "qpos", "rotate_deg",
                              "rotate_rand", "relative_plane", "place_tag", "margin", "check_mode",
                              "need_check_stable"}


def _object_key(record):
    return json.dumps({k: v for k, v in record.items() if k not in RECORD_STATE},
                      sort_keys=True, separators=(",", ":"))


def layout_key(layout):
    """Hash everything except state that reset_layout actually restores."""
    if not isinstance(layout, dict) or not layout:
        return None
    structure = {}
    for kind, groups in layout.items():
        if kind in FIXTURES:
            # Fixture randomization can resolve identical saved recipes to different assets.
            if not isinstance(groups, dict) or groups.get("random"):
                return None
            if kind == "Light" and any(not isinstance(light, dict) or isinstance(light.get("types"), list)
                                       for light in groups.values()):
                return None
            if kind == "Ground":
                materials = groups.get("materials", {})
                if not isinstance(materials, dict) or materials.get("random"):
                    return None
            structure[kind] = {k: v for k, v in groups.items() if k not in POSE_FIELDS} if kind == "Table" else groups
            continue
        if kind not in POSE_OBJECTS:
            if groups:
                return None
            continue
        if not isinstance(groups, dict):
            return None
        objects = structure[kind] = {}
        for category, records in groups.items():
            if not isinstance(records, list):
                return None
            objects[category] = []
            for record in records:
                if not isinstance(record, dict) or not isinstance(record.get("physics", {}), dict):
                    return None
                if record.get("physics", {}).get("type", "rigid") != kind.lower():
                    return None
                objects[category].append(_object_key(record))
            objects[category].sort()
    return hashlib.sha256(json.dumps(structure, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resident_layout_key(manager, slot):
    layout = manager.layout_manager.saved_layouts[slot]
    key = layout_key(layout)
    if not key:
        return None
    live = manager.config[f"env{slot}"]
    if ("Table" in layout) != (manager._tables[slot] is not None):
        return None
    if "Background" in layout:
        # The dome is stage-wide. Compare this slot's recipe to the dome actually loaded.
        background = manager.background_config or {}
        if any(background.get(k) != value for k, value in layout["Background"].items()):
            return None
    for kind, handles in (("Rigid", manager._rigid_and_dynamic_objects[slot]),
                          ("Geometry", manager._geometry_objects[slot])):
        groups = live.get(kind, {})
        expected = [row.get("inst_name") for records in groups.values() for row in records]
        native = manager.layout_manager.object_records_by_type[kind].layout_records_by_env[slot]
        if (len(expected) != len(handles) or set(expected) != set(handles)
                or {row["inst_name"] for row in native} != set(handles)):
            return None
    return key


def reset_layout(manager, slot, layout):
    """Keep the original prims. Return a pose restore to use after the robot settles."""
    live = manager.config[f"env{slot}"]
    previous = manager.layout_manager.saved_layouts[slot]
    poses = []
    table = manager._tables[slot]
    if table is not None:
        target = layout["Table"]
        table.position = target.get("default_pos", [0, 0, 0])
        table.orientation = target.get("default_ori", [1, 0, 0, 0])
        live["Table"]["default_pos"] = table.position
        live["Table"]["default_ori"] = table.orientation
        manager.layout_manager.table_info[slot].update(pos=table.position, height=table.position[2] + table.scale[2] / 2)
        poses.append((table, table.position, table.orientation, not table.is_static))
    for kind, handles in (("Rigid", manager._rigid_and_dynamic_objects[slot]),
                          ("Geometry", manager._geometry_objects[slot])):
        ordered = []
        registry = manager.layout_manager.object_records_by_type[kind].layout_records_by_env
        native = {row["inst_name"]: row for row in registry[slot]}
        for category, incoming in layout.get(kind, {}).items():
            by_asset = defaultdict(deque)
            for raw, saved in zip(previous[kind][category], live[kind][category], strict=True):
                by_asset[_object_key(raw)].append(native[saved["inst_name"]])
            records = []
            for target in incoming:
                saved = by_asset[_object_key(target)].popleft()
                obj = handles[saved["inst_name"]]
                pos = target.get("default_pos", (0, 0, 0))
                ori = target.get("default_ori", (1, 0, 0, 0))
                for field in RECORD_STATE:
                    if field in target:
                        saved[field] = target[field]
                    else:
                        saved.pop(field, None)
                obj.default_pos, obj.default_ori = pos, ori
                poses.append((obj, pos, ori, kind == "Rigid"))
                records.append(saved)
            live[kind][category] = records
            ordered.extend(records)
        registry[slot] = ordered
    manager.layout_manager.set_saved_layout(slot, layout)
    manager.layout_manager.cluttered_generator_init(slot)
    manager.layout_manager.layout_valid[slot] = True

    def restore_poses():
        for obj, pos, ori, movable in poses:
            obj.set_local_pose(translation=pos, orientation=ori)
            if movable:
                obj._apply_default_velocities()

    restore_poses()
    return restore_poses
