"""Create reproducible saved layouts for the custom tableware task.

Uses an explicitly selected reference layout only for room/table/camera fixtures.
No reference layout or asset is modified. Fork/spoon metadata must already exist.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
TASK_NAME = "arrange_tableware_relations"
SPECS = {
    "plate": ("plate", 2, (-0.035, 0.035), (-0.10, -0.06), 0),
    "cup": ("cup", 6, (-0.04, 0.04), (-0.30, -0.26), 60),
    "fork": ("tableware_fork", 0, (0.21, 0.27), (-0.12, -0.06), 150),
    "spoon": ("tableware_spoon", 0, (-0.27, -0.21), (-0.12, -0.06), 150),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def asset_metadata(asset_roots, category, index):
    for root in asset_roots:
        path = Path(root) / "Object/CustomBenchmark/Rigid" / category / f"{index:05d}/metadata.json"
        if path.is_file():
            data = read_json(path)
            box = data["geometry"]["aligned_bbox"]["vertices"]
            if len(box) != 8 or any(len(v) != 3 for v in box):
                raise ValueError(f"Invalid asset bounds: {path}")
            return data
    raise FileNotFoundError(f"Missing metadata for Rigid/{category}/{index:05d}")


def world_bounds(vertices, pos, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    points = [(c*x-s*y+pos[0], s*x+c*y+pos[1], z+pos[2]) for x, y, z in vertices]
    return [min(p[i] for p in points) for i in range(3)], [max(p[i] for p in points) for i in range(3)]


def xy_separated(a, b, margin=0.015):
    return any(a[1][axis] + margin <= b[0][axis] or b[1][axis] + margin <= a[0][axis] for axis in (0, 1))


def build_layout(reference, metadata, seed, layout_id):
    if seed not in (0, 1, 2) or type(layout_id) is not int or layout_id < 0:
        raise ValueError("Expected seed 0/1/2 and a nonnegative integer layout_id")
    # Never carry source task objects, cached prim names or absolute asset paths.
    layout = {key: deepcopy(reference[key]) for key in ("Room", "Table", "Ground", "Background", "Light") if key in reference}
    table = layout["Table"]
    if table.get("default_ori", [1, 0, 0, 0]) != [1, 0, 0, 0]:
        raise ValueError("This task generator requires a horizontal table")
    if table.get("random"):
        raise ValueError("Reference table must name a fixed material")
    surface = table["default_pos"][2] + table["scale"][2] / 2
    table_xy_min = [table["default_pos"][i] - table["scale"][i]/2 for i in (0, 1)]
    table_xy_max = [table["default_pos"][i] + table["scale"][i]/2 for i in (0, 1)]
    # RoboDojo's front camera fixture is part of the environment, not a task prop.
    stand = reference.get("Geometry", {}).get("camera_stand")
    if stand:
        layout["Geometry"] = {"camera_stand": deepcopy(stand)}
        for record in layout["Geometry"]["camera_stand"]:
            for key in ("usd_path", "prim_path", "inst_name"):
                record.pop(key, None)
    for fixture in ("Room", "Table", "Ground"):
        for key in ("usd_path", "mdl_path", "prim_path", "inst_name"):
            layout.get(fixture, {}).pop(key, None)
    rng = random.Random(f"{TASK_NAME}:{seed}:{layout_id}")
    boxes = []
    layout["Rigid"] = {}
    for label, (category, index, xlim, ylim, yaw_limit) in SPECS.items():
        data = metadata[label]
        vertices = data["geometry"]["aligned_bbox"]["vertices"]
        for _ in range(1000):
            yaw = math.radians(rng.uniform(-yaw_limit, yaw_limit))
            pos = [rng.uniform(*xlim), rng.uniform(*ylim), surface - min(v[2] for v in vertices) + 0.002]
            bounds = world_bounds(vertices, pos, yaw)
            inside = all(bounds[0][i] >= table_xy_min[i]+0.03 and bounds[1][i] <= table_xy_max[i]-0.03 for i in (0, 1))
            if inside and all(xy_separated(bounds, other) for other in boxes):
                break
        else:
            raise ValueError(f"Could not place {label} without intersection")
        boxes.append(bounds)
        physics = {"type": "rigid", "mass": data.get("physics", {}).get("mass", 0.05),
                   "collision": True, "contact_report": True, "static_friction": 0.7,
                   "dynamic_friction": 0.5, "restitution": 0.0}
        layout["Rigid"][category] = [{
            "category": category, "category_idx": index, "label": label,
            "group": None, "xlim": list(xlim), "ylim": list(ylim), "zlim": None,
            "qpos": [1, 0, 0, 0], "rotate_deg": yaw_limit, "rotate_rand": bool(yaw_limit),
            "relative_plane": "Table", "place_tag": None, "margin": 0.015,
            "check_mode": "bbox", "need_check_stable": True,
            "default_pos": pos, "default_ori": [math.cos(yaw/2), 0, 0, math.sin(yaw/2)],
            "scale": [1, 1, 1], "physics": physics, "visual": {},
        }]
    # The fork starts on the right, spoon on the left, cup in front: never pre-solved.
    records = {r["label"]: r for rows in layout["Rigid"].values() for r in rows}
    assert records["fork"]["default_pos"][0] > records["plate"]["default_pos"][0]
    assert records["spoon"]["default_pos"][0] < records["plate"]["default_pos"][0]
    assert records["cup"]["default_pos"][1] < records["plate"]["default_pos"][1]
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-layout", type=Path, required=True)
    parser.add_argument("--base-assets", type=Path, default=Path("/data2/skylar/custom-benchmark/assets/releases/custom10-v0.1.0/Assets"))
    parser.add_argument("--output-assets", type=Path, required=True)
    parser.add_argument("--env-cfg", default="arx_x5")
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.count <= 1000 or args.env_cfg != "arx_x5":
        parser.error("Use arx_x5 with 1–1000 layouts per seed")
    reference = read_json(args.reference_layout)
    metadata = {label: asset_metadata([args.output_assets, args.base_assets], spec[0], spec[1]) for label, spec in SPECS.items()}
    generated = []
    for seed in range(3):
        for layout_id in range(args.count):
            layout = build_layout(reference, metadata, seed, layout_id)
            path = args.output_assets / "Eval_Layout/CustomBenchmark" / args.env_cfg / str(seed) / f"{TASK_NAME}_{layout_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            content = json.dumps(layout, ensure_ascii=False, indent=2) + "\n"
            if path.exists() and path.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"Refusing to replace a different existing layout: {path}")
            path.write_text(content, encoding="utf-8")
            generated.append({"seed": seed, "layout_id": layout_id, "path": path.relative_to(args.output_assets).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    report = {"task": TASK_NAME, "env_cfg": args.env_cfg, "count": len(generated),
              "source_fixture_layout": args.reference_layout.as_posix(), "layouts": generated,
              "validation": "Deterministic, disjoint initial XY bounds, on-table placement, initially unsolved. Isaac settling is a separate runtime check."}
    path = args.output_assets.parent / "layout_manifest.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"task": TASK_NAME, "layouts": len(generated), "output_assets": str(args.output_assets)}))


if __name__ == "__main__":
    main()
