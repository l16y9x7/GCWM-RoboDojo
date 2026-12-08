"""Real loopback XPolicyLab WS exchange with a deterministic, non-billable model."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if (ROOT / ".test-deps").is_dir():
    sys.path.insert(0, str(ROOT / ".test-deps"))

from custom_benchmark.adapters.xpolicylab import XPolicyLabAdapter, enable_xpolicylab
enable_xpolicylab()
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from XPolicyLab.utils.process_data import encode_image_bit
import numpy as np


class StubPolicy:
    def prepare_case(self, metadata):
        self.metadata = metadata

    def reset(self):
        self.calls = 0
        self.observations = []

    def update_obs(self, obs):
        self.observations.append(obs)

    def get_action(self):
        self.calls += 1
        if self.calls <= 2:
            return [{"stub_control": "wait"}]
        if self.calls == 3:
            return [{"left_arm_joint_state": [0.0] * 6, "left_ee_joint_state": [1.0],
                     "right_arm_joint_state": [0.0] * 6, "right_ee_joint_state": [1.0]}]
        return []

    def on_trial_end(self, result):
        self.result = result


async def check():
    model = StubPolicy()
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    port = server._server.sockets[0].getsockname()[1]
    try:
        def exchange():
            adapter = XPolicyLabAdapter.websocket(f"ws://127.0.0.1:{port}", run_id="local-stub-probe",
                        task_id="arrange_tableware_relations", wait_marker={"stub_control": "wait"}, request_timeout_s=5)
            try:
                adapter.prepare_case({"benchmark_id": "custom10", "benchmark_version": "0.1.0"})
                adapter.reset()
                color = np.full((16, 16, 3), (220, 35, 15), dtype=np.uint8)
                obs = {"vision": {camera: {"color": encode_image_bit(color)} for camera in
                                   ("cam_head", "cam_left_wrist", "cam_right_wrist")}}
                adapter.update_obs(obs)
                kinds = [adapter.get_action().kind for _ in range(4)]
                assert kinds == ["wait", "wait", "actions", "done"], kinds
                adapter.on_trial_end({"success": False, "probe": True})
                return kinds
            finally:
                adapter.close()
        kinds = await asyncio.to_thread(exchange)
        assert len(model.observations) == 1
        assert model.result["success"] is False and model.result["probe"] is True
        assert model.result["trial_id"] == "local-stub-probe"
        for view in model.observations[0]["vision"].values():
            color = view["color"]
            assert isinstance(color, np.ndarray) and color.shape == (16, 16, 3)
            assert int(color[0, 0, 0]) > int(color[0, 0, 2]) + 150, "RGB order reversed"
        return {"passed": True, "transport": "real_loopback_websocket", "llm_requests": 0,
                "camera_views": 3, "observation_submissions": 1, "responses": kinds,
                "rgb_preserved": True, "reset_and_trial_end": True}
    finally:
        await server.stop()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(check())))
