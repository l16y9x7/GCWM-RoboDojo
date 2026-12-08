"""Read-only asset closure validation using OpenUSD, without starting Isaac/GPUs.

Run inside the independent dependency image with only the release mounted.
Runtime MDL search roots are explicit; unresolved non-runtime assets fail.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import sysconfig
import zipfile


def bootstrap_usd():
    try:
        from pxr import Ar, Sdf, Usd, UsdUtils
    except ModuleNotFoundError:
        # Isaac ships OpenUSD as a Kit extension, not an ordinary pip package.
        # Explicitly bootstrap only that SDK's Python/shared-library paths;
        # re-exec is needed for the ELF loader to observe LD_LIBRARY_PATH.
        if os.environ.get("CUSTOM_BENCHMARK_USD_BOOTSTRAPPED"):
            raise
        sdk = Path(sysconfig.get_paths()["purelib"]) / "isaacsim"
        candidates = sorted((sdk/"extscache").glob("omni.usd.libs-*/pxr"))
        if len(candidates) != 1:
            raise RuntimeError("Expected exactly one pinned Isaac OpenUSD extension")
        extension = candidates[0].parent
        environment = dict(os.environ)
        environment["CUSTOM_BENCHMARK_USD_BOOTSTRAPPED"] = "1"
        environment["PYTHONPATH"] = str(extension) + os.pathsep + environment.get("PYTHONPATH", "")
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(map(str,[extension/"bin",Path(sys.base_prefix)/"lib",sdk/"kit",sdk/"kit/lib"])) + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
        os.execve(sys.executable,[sys.executable,*sys.argv],environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mdl-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    bootstrap_usd()
    from pxr import Ar, Sdf, Usd, UsdUtils
    root = args.assets.resolve()
    if not root.is_dir() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Expected a self-contained asset directory without symlinks")
    mdl = {}
    for search in args.mdl_root:
        for p in search.rglob("*.mdl"):
            mdl.setdefault(p.name, []).append(str(p.resolve()))
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".usd", ".usda", ".usdc", ".usdz"))
    records, errors = [], []
    for path in files:
        item = {"path":path.relative_to(root).as_posix(),"external_dependencies":[],"runtime_material_dependencies":[]}
        try:
            stage = Usd.Stage.Open(str(path))
            if not stage:
                raise ValueError("USD stage did not open")
            layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
            for dependency in [str(p.realPath) for p in layers if p.realPath] + list(assets):
                outer = Ar.SplitPackageRelativePathOuter(dependency)[0] if Ar.IsPackageRelativePath(dependency) else dependency
                if not Path(outer).resolve().is_relative_to(root):
                    if dependency.lower().endswith(".mdl") and Path(dependency).name in mdl:
                        item["runtime_material_dependencies"].append({"reference":dependency,"providers":mdl[Path(dependency).name]})
                    else:
                        item["external_dependencies"].append(dependency)
            item["unresolved_dependencies"] = []
            for dependency in unresolved:
                basename = Path(dependency.replace("\\", "/")).name
                if dependency.lower().endswith(".mdl") and basename in mdl:
                    item["runtime_material_dependencies"].append({"reference":dependency,"providers":mdl[basename]})
                else:
                    item["unresolved_dependencies"].append(dependency)
            if item["external_dependencies"] or item["unresolved_dependencies"]:
                errors.append(item["path"])
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
            errors.append(item["path"])
        records.append(item)
    report = {"benchmark_id":"custom10","benchmark_version":"0.1.0","assets_root":str(root),
        "passed":not errors,"gpu_used":False,"policy_executed":False,"file_count":len(records),
        "runtime_mdl_roots":[str(p) for p in args.mdl_root],"errors":errors,"stages":records}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"passed":report["passed"],"stages":len(records),"errors":errors,"report":str(args.report)}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
