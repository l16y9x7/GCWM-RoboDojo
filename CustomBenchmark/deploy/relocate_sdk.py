"""Image-build migration only: keep SDK dependencies, remove prior benchmark code.

Editable install mappings are rewritten to the SDK's new absolute location.
This is explicit reuse of the pinned dependency image, not a fresh SDK build.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import site

old_root = Path("/workspace/RoboDojo")
old_sdk = old_root / "third_party"
new_sdk = Path("/opt/custom-benchmark-sdk")
if not (old_sdk / "IsaacLab/source/isaaclab/isaaclab").is_dir():
    raise RuntimeError("Pinned dependency image does not contain the expected IsaacLab SDK")
if new_sdk.exists() or old_root.is_symlink() or old_sdk.is_symlink():
    raise RuntimeError("Unexpected SDK migration paths")
shutil.move(str(old_sdk), str(new_sdk))
changes = []
for site_dir in map(Path, site.getsitepackages()):
    paths = list(site_dir.glob("*.pth")) + list(site_dir.glob("*.egg-link"))
    paths += list(site_dir.glob("__editable__*_finder.py"))
    paths += list(site_dir.glob("*.dist-info/direct_url.json"))
    for path in paths:
        before = path.read_text(encoding="utf-8")
        after = before.replace(str(old_sdk), str(new_sdk))
        if after != before:
            path.write_text(after,encoding="utf-8")
            changes.append({"file":str(path),"before_sha256":hashlib.sha256(before.encode()).hexdigest(),
                            "after_sha256":hashlib.sha256(after.encode()).hexdigest()})
        if str(old_root) in after:
            raise RuntimeError("Unresolved old project reference in import metadata: " + str(path))
# Remove only this known old checkout inside the newly built image.
if old_root.resolve() != Path("/workspace/RoboDojo"):
    raise RuntimeError("Unexpected old checkout path")
shutil.rmtree(old_root)
report = {"migration":"retained third-party SDKs, relocated editable mappings, removed prior benchmark source",
          "sdk_root":str(new_sdk),"old_project_removed":not old_root.exists(),"editable_mappings":changes,
          "sdk_directories":[p.name for p in new_sdk.iterdir() if p.is_dir()]}
Path("/opt/custom-benchmark-sdk/migration.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report))
