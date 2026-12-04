"""Offline integration of the actual action-review agent. No simulator or network."""
import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robodojo.arms import ArmToolkit
from robodojo.openai_runtime import run_openai_agent
from robodojo.robodojo_xpl_rgb import RobodojoOfficialColourRobot


class RecordedPixels:
    def __init__(self):
        rng = np.random.default_rng(8)
        self.cap = rng.integers(40, 240, (10, 12, 3), dtype=np.uint8)
        self.base = rng.integers(40, 240, (12, 12, 3), dtype=np.uint8)

    def frame(self, step):
        if step not in range(13):
            raise KeyError("no exposure for step")
        y = 26 if step % 3 == 1 else 18
        pixels = np.full((80, 90, 3), 40, np.uint8)
        pixels[y:y+10, 20:32] = self.cap
        pixels[40:52, 43:55] = self.base
        return pixels

    def artifact(self, name, *, step):
        if name != "cam_head.png":
            raise KeyError("camera missing")
        png = io.BytesIO()
        Image.fromarray(self.frame(step)).save(png, format="PNG")
        return png.getvalue()

    def sim_frames(self, *, step):
        return [{"sim_step": 1, "images": {"cam_head": self.artifact("cam_head.png", step=step)}}]

    def env_steps(self):
        return 12

    def solved(self):
        return False


def call(tool, args, label):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": label, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}


class ActionIntegration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.backend = RecordedPixels()
        self.robo = RobodojoOfficialColourRobot(self.backend)
        self.env = patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop("ROBODOJO_ACTION_CALIBRATION", None)
        self.toolkit = ArmToolkit(self.robo, workspace=self.root, feedback="pure", images=False)

    def calibrated(self):
        config = {"cap_roi": [20,18,32,28], "base_roi": [43,40,55,52],
                  "direction": [0,1], "min_travel_px": 8}
        path = self.root / "calibration.json"
        path.write_text(json.dumps({"press": {"red": {"cam_head": config}}}))
        os.environ["ROBODOJO_ACTION_CALIBRATION"] = str(path)

    def test_calibrated_cells_and_deduplication(self):
        self.calibrated()
        expr = "robo.verify_action('press','a','red','cam_head',[0,[1,1],2])"
        result = self.toolkit.execute_tool("python", {"code": "r = " + expr}).result
        receipt = result["action_verifications"][0]
        self.assertEqual((receipt["status"], receipt["confirmed_count"], receipt["method"]),
                         ("confirmed", 1, "calibrated"))
        self.assertEqual(self.robo.verify_action("press", "a", "red", "cam_head", [0,[1,1],2]),
                         receipt)
        with self.assertRaises(ValueError):
            self.robo.verify_action("press", "newname", "red", "cam_head", [0,1,2])
        with self.assertRaises(ValueError):
            self.robo.verify_action("press", "shifted", "red", "cam_head", [1,2,3])
        self.assertEqual(self.robo.verify_action("press", "b", "red", "cam_head", [3,4,5])["confirmed_count"], 2)
        self.assertEqual(self.robo.verify_action("press", "a", "red", "cam_head", [0,1,2])["confirmed_count"], 2)
        history = (self.root / "action_verifications.jsonl").read_text().splitlines()
        self.assertEqual(len(history), 1)
        self.assertEqual(json.loads(history[0])["attempt_id"], "a")
        fresh = RobodojoOfficialColourRobot(self.backend)
        self.assertEqual(fresh.verify_action("press","a","red","cam_head",[0,1,2])["confirmed_count"], 1)

    def test_missing_wrist_in_intermediate_frame(self):
        receipt = self.robo.verify_action("press","a","red","cam_right_wrist",[[0,1],[1,1],[2,1]])
        self.assertEqual((receipt["status"],receipt["pending_count"],receipt["confirmed_count"]),
                         ("unknown",1,0))
        self.calibrated()
        fixed = self.robo.verify_action("press","a","red","cam_head",[0,1,2])
        self.assertEqual((fixed["status"],fixed["pending_count"],fixed["confirmed_count"]),
                         ("confirmed",0,1))

    def test_runtime_pure_visual_review(self):
        seen = []
        secret = "planner_context_must_not_reach_observer"
        def transport(url, body, timeout_s):
            i = len(seen)
            if i == 0:
                self.assertIn(secret, str(body["messages"]))
                msg = call("python", {"code":"r = robo.verify_action('press','a','red','cam_head',[0,1,2])"}, "plan")
            elif i == 1:
                self.assertNotIn("tools", body)
                self.assertNotIn(secret, str(body["messages"]))
                self.assertEqual([m["role"] for m in body["messages"]], ["system","user"])
                parts = body["messages"][1]["content"]
                actual = []
                for part in parts:
                    if part["type"] == "image_url":
                        data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                        actual.append(np.asarray(Image.open(io.BytesIO(data))))
                self.assertEqual(len(actual),3)
                for j,pixels in enumerate(actual):
                    np.testing.assert_array_equal(pixels, self.backend.frame(j))
                # The mock observer recognizes the marker only from the supplied images.
                positions = []
                for pixels in actual:
                    mask = (pixels[:,20:32] != 40).any(axis=(1,2))
                    positions.append(int(np.where(mask)[0].min()))
                status = "confirmed" if positions == [18,26,18] else "unknown"
                evidence = {k: {"status": status, "evidence": "cap rows " + str(positions)}
                            for k in ("initial","down","rebound")}
                msg = {"role":"assistant", "content":json.dumps(evidence)}
            else:
                self.assertEqual(i,2)
                payload = [m for m in body["messages"] if m["role"]=="tool"][-1]["content"]
                feedback = json.loads(payload)
                self.assertEqual(feedback["action_verifications"][0]["confirmed_count"],1)
                msg=call("finish",{"status":"stuck","summary":"offline smoke"},"done")
            seen.append(i)
            return 200, {"choices":[{"message":msg,"finish_reason":"stop"}],
                         "usage":{"prompt_tokens":10+i,"completion_tokens":3+i}}
        result = run_openai_agent(secret,[],self.toolkit,model="mock",base_url="mock://offline",api_key=None,
                                  max_turns=5,budget_s=15,out_dir=self.root / "out",transport=transport,retries=0)
        self.assertEqual(result["status"],"completed",result)
        self.assertEqual(result["errors"],[])
        self.assertEqual(seen,[0,1,2])
        self.assertEqual((result["requests"],result["input_tokens"],result["output_tokens"],result["total_tokens"]),
                         (3,33,12,45))
        self.assertEqual(result["request_profile"],[10,21,33])
        self.assertEqual([(r["request"], r["tool"]) for r in result["tool_requests"]],
                         [(1,"python"),(3,"finish")])
        self.assertEqual(self.toolkit.finish["status"],"stuck")
        self.assertIsNone(self.robo._action_checks.reviewer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
