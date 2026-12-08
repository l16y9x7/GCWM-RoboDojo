"""Build an independent custom10 asset release from explicit, read-only sources.

No policy, simulator, GPU, Docker or existing service is started by this tool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

DATA_ROOT = Path("/data2/skylar/custom-benchmark")
OFFICIAL = Path("/data2/skylar/robodojo-sim/Assets")
CUSTOM = Path("/data2/skylar/robodojo-custom-assets/Assets")
VERSION = "custom10-v0.1.0"
RELEASE = DATA_ROOT / "assets/releases" / VERSION
ASSETS = RELEASE / "Assets"
SOURCE_ROOT = Path("/data2/skylar/robodojo-custom-assets/sources/robodojo_assets_20261207")
EXPECTED_CUSTOM = {
    "Object/RoboDojo/Rigid/tableware_fork/00000/object.usd":"48b8fd1aac2240b6cf409a4eae6ec4e59a4f4212678eddafe8a995b038a8fde8",
    "Object/RoboDojo/Rigid/tableware_spoon/00000/object.usd":"6c93c08bb2dfa28b4063bda97263c8a23c60f6e8ca256eca4e0320c9e8c84874",
}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024*1024), b""):
            value.update(data)
    return value.hexdigest()


def discover():
    groups = [
        (CUSTOM,"Object/RoboDojo/Rigid/tableware_fork/00000"),
        (CUSTOM,"Object/RoboDojo/Rigid/tableware_spoon/00000"),
        (CUSTOM,"Eval_Layout/RoboDojo/arx_x5"),
        (OFFICIAL,"Object/RoboDojo/Rigid/plate/00002"),
        (OFFICIAL,"Object/RoboDojo/Rigid/cup/00006"),
        (OFFICIAL,"Object/RoboDojo/Geometry/camera_stand/00000"),
        (OFFICIAL,"Robots/x5"),
        (OFFICIAL,"Room/Simple_Room_nolight"),
        (OFFICIAL,"Material/material_0122"),
        (OFFICIAL,"Material/material_0564"),
        (OFFICIAL,"Background/brown_photostudio_02_4k.hdr"),
        (OFFICIAL,"Sensor/Camera"),
    ]
    result = {"operation":"read_only_discovery","benchmark_id":"custom10","version":"0.1.0",
              "target":str(DATA_ROOT),"groups":[],"robot_config":None}
    for root, relative in groups:
        path = root / relative
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        if relative.startswith("Eval_Layout"):
            files = [p for p in files if p.name.startswith("arrange_tableware_relations_")]
        result["groups"].append({"root":str(root),"relative":relative,"exists":path.exists(),
            "files":[{"path":str(p.relative_to(root)),"bytes":p.stat().st_size,
                      "symlink":p.is_symlink(),"resolved":str(p.resolve())} for p in files]})
    config = OFFICIAL / "Robots/x5/robot_config.yml"
    if config.is_file():
        result["robot_config"] = config.read_text()
    result["file_count"] = sum(len(g["files"]) for g in result["groups"])
    result["total_bytes"] = sum(f["bytes"] for g in result["groups"] for f in g["files"])
    result["source_collection"] = {"path":str(SOURCE_ROOT),"exists":SOURCE_ROOT.is_dir(),
        "files":sum(1 for p in SOURCE_ROOT.rglob("*") if p.is_file()) if SOURCE_ROOT.is_dir() else 0}
    return result


def safe_destination(path):
    """All mutation must remain below the independent data root, without links."""
    expected = Path("/data2/skylar/custom-benchmark")
    if DATA_ROOT != expected or not path.is_relative_to(expected):
        raise ValueError("Refusing destination outside the independent benchmark root")
    for parent in [path, *path.parents]:
        if parent.is_symlink():
            raise ValueError("Refusing a symlink destination: " + str(parent))
        if parent == expected:
            break
    if path.resolve().is_relative_to(expected.resolve()) is False:
        raise ValueError("Resolved destination escaped the independent root")
    return path


def write_exact(path, content):
    safe_destination(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError("Refusing to overwrite a different release file: " + str(path))
        return
    with path.open("xb") as stream:
        stream.write(content)


def mapped_relative(relative):
    return relative.replace("Object/RoboDojo/", "Object/CustomBenchmark/").replace(
        "Eval_Layout/RoboDojo/", "Eval_Layout/CustomBenchmark/")


def portable_text(data):
    text = data.decode("utf-8")
    for old in (str(OFFICIAL), str(CUSTOM), "/workspace/RoboDojo/Assets", "/data3/RoboDojoGo/RoboDojo/Assets"):
        text = text.replace(old, "$CustomBenchmark_ASSETS")
    text = text.replace("$RoboDojo_ASSETS", "$CustomBenchmark_ASSETS").replace("$RoboDojo_CONF", "$CustomBenchmark_CONF")
    text = text.replace("Object/RoboDojo/", "Object/CustomBenchmark/").replace("Eval_Layout/RoboDojo/", "Eval_Layout/CustomBenchmark/")
    return text.encode("utf-8")


def copy_entry(source, destination, source_root, kind):
    if (source.is_symlink() and kind != "runtime_dependency") or not source.resolve().is_relative_to(source_root.resolve()):
        raise ValueError("Source escaped its reviewed root: " + str(source))
    before = digest(source)
    data = source.read_bytes()
    # Provenance and downloaded source documents retain original references.
    derived = data
    if kind == "runtime" and ("Eval_Layout" in destination.parts or source.suffix.lower() in (".urdf", ".srdf", ".yml", ".yaml", ".usda")):
        derived = portable_text(data)
    write_exact(destination, derived)
    if digest(source) != before:
        raise RuntimeError("Source changed during copy: " + str(source))
    return {"path":destination.relative_to(DATA_ROOT).as_posix(),"source":str(source),
            "source_sha256":before,"sha256":digest(destination),"bytes":len(derived),
            "kind":kind,"namespace_or_path_rewritten":derived != data,
            **({"source_internal_symlink_dereferenced":str(source.resolve())} if source.is_symlink() else {})}


def urdf_dependencies(root):
    results = []
    for urdf in sorted(root.rglob("*.urdf")):
        for element in ET.parse(urdf).iter():
            value = element.get("filename")
            if not value:
                continue
            if value.startswith("package://"):
                raise ValueError("URDF package reference needs an explicit package map: " + value)
            path = (urdf.parent / value).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise FileNotFoundError(f"Missing or external URDF dependency: {urdf}: {value}")
            results.append({"urdf":urdf.relative_to(root).as_posix(),"reference":value,
                            "resolved":path.relative_to(root).as_posix(),"sha256":digest(path)})
    return results


def prepare():
    inventory = discover()
    if not all(g["exists"] for g in inventory["groups"]):
        raise FileNotFoundError("A required source asset group is missing")
    for relative, expected in EXPECTED_CUSTOM.items():
        if digest(CUSTOM / relative) != expected:
            raise ValueError("Validated custom asset changed: " + relative)
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(SOURCE_ROOT)
    for child in ("sources", "layouts", "results", "validation", "assets/releases"):
        safe_destination(DATA_ROOT / child).mkdir(parents=True, exist_ok=True)
    files = []
    for group in inventory["groups"]:
        root = Path(group["root"])
        for entry in group["files"]:
            relative = entry["path"]
            files.append(copy_entry(root / relative, ASSETS / mapped_relative(relative), root, "runtime"))
    for source in sorted(SOURCE_ROOT.rglob("*")):
        if source.is_file():
            target = DATA_ROOT / "sources/initial-assets-20261207" / source.relative_to(SOURCE_ROOT)
            files.append(copy_entry(source, target, SOURCE_ROOT, "source"))
    dependencies = urdf_dependencies(ASSETS)
    manifest = {"benchmark_id":"custom10","benchmark_version":"0.1.0","release_id":VERSION,
        "assets_root":str(ASSETS),"source_roots":[str(OFFICIAL),str(CUSTOM),str(SOURCE_ROOT)],
        "authoritative_host":"192.168.100.63","no_runtime_symlinks":True,
        "source_files_unchanged_during_copy":True,"files":files,
        "file_count":len(files),"total_bytes":sum(f["bytes"] for f in files),
        "urdf_dependencies":dependencies,
        "usd_validation":"Pending independent OpenUSD/Isaac runtime dependency check; run assets_validate.py",
        "physical_validation_source":{"task":"arrange_tableware_relations","seed":0,"layout_id":0,
            "environment_smoke_checks":14,"policy_executed":False,"validated_spoon_sha256":EXPECTED_CUSTOM["Object/RoboDojo/Rigid/tableware_spoon/00000/object.usd"]}}
    write_exact(RELEASE / "asset_manifest.json", (json.dumps(manifest,indent=2)+"\n").encode())
    layouts = [{"path":f["path"],"sha256":f["sha256"]} for f in files if "/Eval_Layout/" in f["path"]]
    if len(layouts) != 15:
        raise ValueError("Expected the 15 validated layouts")
    write_exact(DATA_ROOT / "layouts" / (VERSION+".json"), (json.dumps({"release_id":VERSION,"layouts":layouts},indent=2)+"\n").encode())
    return manifest


def verify():
    manifest = json.loads((RELEASE / "asset_manifest.json").read_text())
    for entry in manifest["files"]:
        path = safe_destination(DATA_ROOT / entry["path"])
        if path.is_symlink() or digest(path) != entry["sha256"]:
            raise ValueError("Release verification failed: " + str(path))
    urdf_dependencies(ASSETS)
    return {"benchmark_id":"custom10","release_id":VERSION,"verified":True,
            "file_count":manifest["file_count"],"total_bytes":manifest["total_bytes"],
            "manifest_sha256":digest(RELEASE / "asset_manifest.json")}


def prepare_runtime():
    """Copy the exact extension/material caches used by the passing smoke."""
    sources = {
        "extensions":Path("/data2/skylar/robodojo-custom-assets/generated/validation_20261208_100909/extensions"),
        "material_cache":Path("/data2/skylar/robodojo-custom-assets/generated/validation_20261208_102431/material_cache"),
    }
    target = DATA_ROOT / "runtime/dependencies" / VERSION
    files = []
    for name, source_root in sources.items():
        if not source_root.is_dir():
            raise FileNotFoundError(source_root)
        for source in sorted(source_root.rglob("*")):
            if source.is_file():
                files.append(copy_entry(source,target/name/source.relative_to(source_root),source_root,"runtime_dependency"))
    report = {"benchmark_id":"custom10","benchmark_version":"0.1.0","release_id":VERSION,
        "dependency_image_id":"sha256:938415e75af66c84f55aab816ed64dfce4d17713d69bbd3c1b2e22770d348bd8",
        "provenance":"Exact private extension/material directories from passing seed0/layout0 physics smoke; no old-root runtime mounts required",
        "root":str(target),"files":files,"file_count":len(files),"total_bytes":sum(f["bytes"] for f in files)}
    write_exact(target / "dependency_manifest.json",(json.dumps(report,indent=2)+"\n").encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("discover","prepare","verify","prepare-runtime"))
    args = parser.parse_args()
    result = {"discover":discover,"prepare":prepare,"verify":verify,"prepare-runtime":prepare_runtime}[args.action]()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
