import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sim_execution.runtime import DockerRuntime, Settings


class ExplicitLayoutTests(unittest.TestCase):
    def test_wave_manifest_preserves_duplicate_layouts_and_legacy_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings.__new__(Settings)
            settings.results_path = Path(tmp)
            settings.policy_ws_url = "ws://localhost:1234"
            settings.policy_access_url = "http://localhost:2345"
            settings.policy_access_token = ""
            settings.policy_name = "test-policy"
            settings.env_cfg = "arx_x5"
            settings.action_type = "ee"
            settings.container_prefix = "sim-test"
            docker = DockerRuntime(settings)
            members = [{"payload": {
                "task_name": "stack_blocks", "policy_id": "test-policy", "seed": 2,
                "layout_id": layout, "execution_id": f"exec-{i}", "workstation_id": f"ws-{i}",
                "policy_session_id": f"session-{i}", "simulation_run_id": f"sim-{i}",
            }} for i, layout in enumerate([4, 0, 4])]
            manifest = Path(tmp, "_runtime", "waves", "wave-test.json")
            def launch():
                return docker.start_eval_wave("3", "wave-test", members, Path(tmp, "wave.log"))

            with patch("sim_execution.runtime.subprocess.Popen") as popen:
                launch()
                self.assertIn("--seed 2", popen.call_args.args[0][-1])
                items = json.loads(manifest.read_text())["items"]
                self.assertEqual([(i["seed"], i["layout_id"]) for i in items], [(2, 4), (2, 0), (2, 4)])
                members[0]["payload"]["seed"] = 0
                launch()
                items = json.loads(manifest.read_text())["items"]
                self.assertEqual([(i["seed"], i["layout_id"]) for i in items], [(0, 4), (2, 0), (2, 4)])
                del members[0]["payload"]["layout_id"]
                with self.assertRaisesRegex(ValueError, "separate waves"):
                    launch()
                for member in members:
                    member["payload"].pop("layout_id", None)
                launch()
                self.assertTrue(all("layout_id" not in i for i in json.loads(manifest.read_text())["items"]))

    def test_layout_resolution_uses_file_suffix_in_the_chosen_seed(self):
        from env.seed_manager.seed_manager import SeedManager
        with tempfile.TemporaryDirectory() as tmp, patch("env.seed_manager.seed_manager.ASSETS_PATH", tmp):
            directory = Path(tmp, "Eval_Layout", "RoboDojo", "arx_x5", "2")
            directory.mkdir(parents=True)
            for layout in (0, 4):
                (directory / f"stack_blocks_{layout}.json").write_text(json.dumps({"id": layout}))
            manager = SeedManager({"num_envs": 3, "task_name": "stack_blocks", "config_name": "arx_x5", "seed": 2})
            manager.init_eval()
            self.assertEqual(manager.get_seeds(max_count=2), [0, 1])
            manager.select_layouts([4, 0, 4])
            seeds = manager.get_seeds(max_count=3)
            self.assertEqual([manager.get_seed_scene_info(i)["id"] for i in seeds], [4, 0, 4])
            self.assertIsNone(manager.get_seeds())
            other = directory.parent / "0"
            other.mkdir()
            (other / "stack_blocks_004.json").write_text(json.dumps({"id": 104}))
            manager.select_layouts([4, 0, 4], [0, 2, 2])
            self.assertEqual(manager.get_seeds(max_count=3), [4, 0, 4])
            self.assertEqual([manager.get_seed_scene_info(k, i)["id"] for i, k in enumerate([4, 0, 4])],
                             [104, 0, 4])
            with self.assertRaises(ValueError):
                manager.select_layouts([1, 0, 4], [0, 2, 2])
