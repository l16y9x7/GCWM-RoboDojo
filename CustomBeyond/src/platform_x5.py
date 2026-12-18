"""Reject any change to the X5 model, robot configuration, control cadence or cameras."""

import hashlib
import json
from pathlib import Path

from custom_benchmark.simulation.bootstrap import RUNTIME_ROOT, activate

OUT = Path("/output")
EXPECTED = {
    "env_cfg/arx_x5.yml": "7691350159fdeca92fd1b0b2da36913464ccdea3f3251eefb0176aa51db0807f",
    "env_cfg/robot/dual_x5.yml": "4eefaccc75c5f83443b7bb85ef1de68ee7a3772e27af2b04a5e8d8769ab9baa1",
    "env/robot_manager/robot_config/x5.py": "13d35630f833d1b0a1e3df0bea05f843e88aae1248b59af8aadfefa9cad29bbb",
    "env/robot_manager/robot_class/x5.py": "73005a540e4acf61272da80799032104ee2c2bba3458032b70278ac67fec2a6c",
    "env_cfg/camera/camera_config.yml": "c1752170da855e735beba27fddbf78dad16f2395e4ef8b24e9827a768e616a62",
    "env_cfg/sim/sim_config.yml": "e442ede1c3d90fcfb50b9461c854d31b22dad9bfbb23397db228b27a6a486963",
}


def verify_robot():
    assets = activate("/benchmark-assets")
    checks = {
        k: hashlib.sha256((RUNTIME_ROOT / k).read_text().encode()).hexdigest() for k in EXPECTED
    }
    if checks != EXPECTED:
        raise ValueError("X5 control or calibration drift")
    usd = assets / "Robots/x5/ARX.usd"
    if any(p.name != "Robots" for p in assets.iterdir()):
        raise ValueError("Unrelated asset mount")
    checks["ARX.usd"] = hashlib.sha256(usd.read_bytes()).hexdigest()
    if checks["ARX.usd"] != "5723a835bf5627a935a8dabb3a44447725bd1465243ce791e221b3e990121d63":
        raise ValueError("X5 model does not match")
    for name, digest in {
        "robot_config.yml": "9de4f63b84c0f730623c09af7a2d530d84973981397280b6e4b626b50ba6f1c9",
        "X5A.urdf": "7aaa308a1a5b6a213d914db86ba09ddd6252f25cb498ac9a148bfa6c7166a423",
    }.items():
        checks[name] = hashlib.sha256((usd.parent / name).read_bytes()).hexdigest()
        if checks[name] != digest:
            raise ValueError("Robot data drift " + name)
    (OUT / "fingerprints.json").write_text(json.dumps(checks, indent=2))
