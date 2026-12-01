import io
import json
import tempfile
import unittest

from result_store import ResultStore
from result_store.command_history import result_commands, simulation_run


class CommandHistoryTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = ResultStore(root.name)
        self.store.create(dict(identity=dict(batch_id="b", item_id="i", execution_id="e", simulation_run_id="r"),
                               task_name="stack_blocks", seed=0, layout_id=1, policy_id="p", result={"success": False}))
        self.trace = dict(schema="executed-actions-v1", task="stack_blocks", seed=0, layout=1,
                          simulation_run_id="r", layout_sha256="a"*64, actions=[{"joint": [i]} for i in range(3)])
        self.turns = [dict(index=0, tool="python", env_steps=0), dict(index=1, tool="python", env_steps=1),
                      dict(index=2, tool="python", env_steps=2)]

    def attach(self, name, value):
        data = json.dumps(value).encode()
        self.store.put_artifact("b", "r", name, io.BytesIO(data), len(data), kind="other", content_type="application/json")

    def test_boundaries_retain_cell_numbers_and_stop_at_selected_command(self):
        self.attach("actions.json", self.trace)
        self.attach("tool_turns.json", self.turns)
        rows = result_commands(self.store, "b", "r")["commands"]
        self.assertEqual(rows, [dict(cell=2, start_step=0, end_step=1), dict(cell=3, start_step=1, end_step=3)])
        prefix = result_commands(self.store, "b", "r", 2)
        self.assertEqual(prefix["actions"], self.trace["actions"][:1])
        self.assertEqual(prefix["action_step"], 1)

    def test_old_record_and_wrong_run_or_incomplete_steps(self):
        with self.assertRaisesRegex(ValueError, "actions.json"):
            result_commands(self.store, "b", "r")
        from result_store.command_history import boundaries
        result = self.store.get("b", "r")
        for trace, turns in [({**self.trace, "layout": 2}, self.turns),
                             ({**self.trace, "simulation_run_id": "other"}, self.turns),
                             (self.trace, self.turns[:-1]),
                             (self.trace, [dict(index=0, tool="python", env_steps=None)]),
                             (self.trace, self.turns[::-1])]:
            with self.subTest(trace=trace, turns=turns), self.assertRaises(ValueError):
                boundaries(trace, turns, result)

    def test_policy_record_directory_and_simulator_run_are_joined_by_identity(self):
        self.attach("actions.json", self.trace)
        directory = self.store.record_dir("b", "stack_blocks_l1_s0-1700000000")
        directory.mkdir(parents=True)
        metadata = {"batch_id":"b", "simulation_run_id":"r", "eval_seed":0}
        (directory / "batch_runtime.json").write_text(json.dumps(metadata))
        (directory / "tool_turns.json").write_text(json.dumps(self.turns))
        store = ResultStore(self.store.root, history_root=self.store.root)
        run = simulation_run(store, "b", directory.name)
        self.assertEqual(run, "r")
        self.assertEqual(result_commands(store, "b", run, 3)["action_step"], 3)
        (directory / "batch_runtime.json").write_text(json.dumps({**metadata, "simulation_run_id":"other"}))
        store = ResultStore(self.store.root, history_root=self.store.root)
        with self.assertRaisesRegex(ValueError, "tool_turns.json"):
            result_commands(store, "b", "r")
