"""Verify the XPolicyLab parent-workspace config contract without a simulator."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from custom_benchmark.adapters.xpolicylab import enable_xpolicylab


def main():
    manifest = json.loads((ROOT / "env_cfg/SNAPSHOT.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        for directory in (ROOT, ROOT / "runtime"):
            actual = hashlib.sha256((directory / item["path"]).read_bytes()).hexdigest()
            if actual != item["sha256"]:
                raise AssertionError(f"Parent/runtime environment config drift: {directory / item['path']}")
    enable_xpolicylab()
    from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_action_dim
    dimensions = get_robot_action_dim_info("arx_x5")
    if dimensions != {"arm_dim": [6, 6], "ee_dim": [1, 1]}:
        raise AssertionError(f"Unexpected ARX action dimensions: {dimensions}")
    total = get_action_dim("arx_x5")
    if total != 14:
        raise AssertionError(f"Unexpected total action dimensions: {total}")
    print(json.dumps({"passed": True, "config_files_verified": len(manifest["files"]),
                      "action_dimensions": dimensions, "total_action_dimensions": total}))


if __name__ == "__main__":
    main()
