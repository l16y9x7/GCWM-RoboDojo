import io
import json
import tempfile
import unittest

from result_store import ResultStore
from result_store.command_history import boundaries, result_commands


class CommandHistoryTests(unittest.TestCase):
    def setUp(self):
        self.new_store()
        self.trace = dict(schema="executed-actions-v1", task="stack_blocks", seed=0, layout=1,
                          simulation_run_id="r", layout_sha256="a"*64, actions=[{"joint": [i]} for i in range(3)])
        self.turns = [dict(index=0, tool="python", env_steps=0), dict(index=1, tool="python", env_steps=1),
                      dict(index=2, tool="python", env_steps=2)]

    def new_store(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = ResultStore(root.name)
        self.store.create(dict(identity=dict(batch_id="b", item_id="i", execution_id="e", simulation_run_id="r"),
                               task_name="stack_blocks", seed=0, layout_id=1, policy_id="p", result={"success": False}))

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
        result = self.store.get("b", "r")
        for trace, turns in [({**self.trace, "layout": 2}, self.turns),
                             ({**self.trace, "simulation_run_id": "other"}, self.turns),
                             (self.trace, self.turns[:-1]),
                             (self.trace, [dict(index=0, tool="python", env_steps=None)]),
                             (self.trace, self.turns[::-1])]:
            with self.subTest(trace=trace, turns=turns), self.assertRaises(ValueError):
                boundaries(trace, turns, result)

    def test_action_arrays_reject_replay_without_requiring_tool_turns(self):
        for trace in ([], [{"step": 0, "action": {"joint": [0]}, "status": "executed"}]):
            with self.subTest(trace=trace):
                self.new_store()
                self.attach("actions.json", trace)
                for cell in (None, 1):
                    with self.assertRaisesRegex(ValueError, "暂不支持命令回放.*仿真视频"):
                        result_commands(self.store, "b", "r", cell)
                with self.assertRaisesRegex(ValueError, "暂不支持命令回放"):
                    boundaries(trace, self.turns, self.store.get("b", "r"))

    def test_malformed_action_values_raise_validation_errors(self):
        for trace in (None, True, 4, "invalid"):
            with self.subTest(trace=trace):
                self.new_store()
                self.attach("actions.json", trace)
                with self.assertRaisesRegex(ValueError, "动作记录格式有误"):
                    result_commands(self.store, "b", "r")
                with self.assertRaisesRegex(ValueError, "动作记录格式有误"):
                    boundaries(trace, self.turns, self.store.get("b", "r"))

    def test_schema_and_layout_proof_are_still_required(self):
        for changes in ({"schema": "unknown"}, {"layout_sha256": ""}, {"actions": None},
                        {"task": "other"}, {"seed": 1}, {"layout": 2},
                        {"simulation_run_id": "other"}):
            with self.subTest(changes=changes):
                self.new_store()
                self.attach("tool_turns.json", self.turns)
                self.attach("actions.json", {**self.trace, **changes})
                for cell in (None, 2):
                    with self.assertRaises(ValueError):
                        result_commands(self.store, "b", "r", cell)
