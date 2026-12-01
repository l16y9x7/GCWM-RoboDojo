import json
from pathlib import Path
import tempfile
import unittest

from sim_execution.command_replay import Worker, validate
from src.eval_client.command_restore import translated_instances


class CommandSnapshotsTests(unittest.TestCase):
    def setUp(self):
        self.prefix = dict(schema="action-prefix-v1", task="stack_blocks", seed=0, layout=1,
                           layout_sha256="a" * 64, actions=[{}], action_step=1,
                           command=dict(cell=1, start_step=0, end_step=1))
        self.state = {**self.prefix, "schema": "post-command-v1", "robots": [{}],
                      "physics_step": 10, "objects": {"block_2_7": {"kind": "Rigid"}}}
        self.state.pop("actions")

    def test_replay_requires_full_prefix_and_safe_configuration(self):
        self.assertEqual(validate(self.prefix), ["replay"])
        for update in ({"actions": []}, {"action_step": 0}, {"config_name": "../outside"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate({**self.prefix, **update})

    def test_catalog_separates_legacy_capabilities(self):
        self.assertEqual(validate(self.state), ["physical"])
        for obj in ({"kind": "Garment"}, {"kind": "Fluid"}):
            self.assertEqual(validate({**self.state, "objects": {"asset": obj}}), [])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            worker = Worker(path / "archive", path / "jobs")
            self.addCleanup(worker.executor.shutdown)
            directory = worker.archive / "stack_blocks/policy/arx_x5/0_test/run/episode_0000001_snapshots"
            directory.mkdir(parents=True)
            (directory / "command_0000001.json").write_text(json.dumps(self.state))
            self.assertEqual(worker.inventory(), [dict(task="stack_blocks", seed=0, layout=1, count=1)])
            self.assertEqual(worker.catalog("stack_blocks", 0, 1)[0]["modes"], ["physical"])
            self.assertEqual(worker.catalog("stack_blocks", 1, 1), [])

    def test_completed_reconstruction_is_linked_only_to_its_original_record(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            worker = Worker(path / "archive", path / "jobs")
            worker.run = lambda directory, saved, mode: worker.status(directory, "completed")
            origin = {"batch": "batch-1", "run": "run-1"}
            result = worker.submit({"snapshot": {**self.prefix, "simulation_run_id": "run-1"},
                                    "mode": "replay", "origin": origin})
            worker.executor.shutdown(wait=True)
            [row] = worker.history()
            self.assertEqual((row["batch"], row["run"], row["cell"], row["job"], row["status"]),
                             ("batch-1", "run-1", 1, result["job"], "completed"))

    def test_duplicates_require_consistent_translation_across_whole_layout(self):
        live = {name: ("Rigid", None) for name in ("toy_2_0", "toy_2_1", "pen_0_2")}
        saved = {name: {"kind": "Rigid"} for name in ("toy_2_12", "toy_2_13", "pen_0_14")}
        self.assertEqual(translated_instances(live, saved)["toy_2_1"], "toy_2_13")
        saved["pen_0_17"] = saved.pop("pen_0_14")
        self.assertEqual(translated_instances(live, saved), {})
