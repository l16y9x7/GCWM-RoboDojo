"""CPU-only protocol check for the pinned image. This deliberately cannot succeed at a task."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, "/beyond")
import platform_worker as worker
from custom_benchmark.simulation import config
from custom_benchmark.simulation.recording import save_json


class FrameSource:
    def __init__(self, app, spec):
        self.spec = spec
        self.steps = 0
        self.done = False
        self.judge = None
        self.action = {
            s + "_" + name: [0.0] * n
            for s in ("left", "right")
            for name, n in (("arm_joint_state", 6), ("ee_joint_state", 1))
        }

    def start(self):
        pass

    def close(self):
        pass

    def result(self):
        return {"score": 0, "success": False, "failure": None}

    def advance(self, action):
        self.action = action
        self.steps += 1

    def get_obs(self, *, native_gripper):
        assert native_gripper
        state = {
            **self.action,
            "left_ee_pose": [0.0] * 7,
            "right_ee_pose": [0.0] * 7,
            "secret": 123,
        }
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[..., 0] = np.arange(640) % 256
        image[..., 1] = self.steps
        views = {key: dict(color=image, depth=None) for key in worker.VIEWS}
        return dict(state=state, vision=views, metadata={"not_for_policy": True})


if __name__ == "__main__":
    output = Path("/output")
    identity = json.loads((output / "request.json").read_text())["identity"]
    assert identity["node_id"] == "cb-replay"
    config.launch_app = lambda **_: SimpleNamespace(close=lambda: None)
    sys.modules["station"] = SimpleNamespace(Station=FrameSource)
    result = worker.run(identity)
    result.update(probe=True, synthetic_fixture=True, external_policy_executed=False)
    save_json(output / "result.json", result)
