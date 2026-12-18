import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from result_store import ResultStore


class LiveFramesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.store = ResultStore(root / "published", agent_results_root=root / "agents")
        self.item = {"batch_id": "batch-live", "item_id": "item-live", "execution_id": "exec-live",
                     "simulation_run_id": "sim-live", "task_name": "test", "state": "running"}
        self.directory = root / "agents" / "episode"
        self.directory.mkdir(parents=True)
        (self.directory / "batch_runtime.json").write_text(json.dumps(self.item))
        self.camera("0000", "cam_head")
        self.camera("0001/sim_001", "cam_head", "cam_left_wrist", "cam_right_wrist")
        (self.directory / "steps/0001/frames.json").write_text('[{"name":"sim_001","sim_step":11}]')

    def camera(self, folder, *cameras):
        path = self.directory / "steps" / folder
        path.mkdir(parents=True, exist_ok=True)
        for camera in cameras:
            (path / (camera + ".png")).write_bytes(b"frame")

    def poll(self, since=""):
        return self.store.live_frames(self.item["batch_id"], self.item, since)

    def test_camera_index_matches_replay_without_reading_model_history(self):
        (self.directory / "prompt.txt").write_text("test")
        full = self.store.live_replay(self.item["batch_id"], self.item)
        with patch.object(self.store.history, "live_artifacts", side_effect=AssertionError), \
                patch.object(self.store, "_build_replay", side_effect=AssertionError):
            initial = self.poll()
            self.assertEqual(initial["frames"], full["frames"])
            self.assertEqual(len(initial["frames"][1]["images"]), 3)
            self.assertEqual(initial["frames"][1]["sim_step"], 11)
            self.assertNotIn("replay", initial)
            (self.directory / "calls.live.jsonl").write_text('{"tool": "wait"}\n')
            same = self.poll(initial["revision"])
            self.assertEqual(same["revision"], initial["revision"])
            self.assertNotIn("frames", same)

    def test_growing_observation_replaces_tail_then_changed_prefix_resets(self):
        initial = self.poll()
        self.camera("0001/final", "cam_head")
        self.camera("0002/final", "cam_right_wrist")
        update = self.poll(initial["revision"])
        self.assertEqual(update["replace_from"], 1)
        self.assertEqual([f["observation_step"] for f in update["frames"]], [1, 1, 2])
        self.assertEqual(initial["frames"][:1] + update["frames"], self.poll()["frames"])
        self.assertNotIn("frames", self.poll(update["revision"]))
        (self.directory / "steps/0000/frames.json").write_text("[]")
        reset = self.poll(update["revision"])
        self.assertEqual(reset["replace_from"], 0)
        self.assertEqual(reset["frames"], self.poll()["frames"])

    def test_other_execution_cannot_reuse_frames(self):
        initial = self.poll()
        self.item["execution_id"] = "retry"
        self.assertNotIn("frames", self.poll(initial["revision"]))
