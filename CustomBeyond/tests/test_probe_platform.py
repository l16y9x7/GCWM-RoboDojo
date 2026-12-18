"""Regression checks for independent command and X5 feedback verification."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from probe_controller import controller_targets
from probe_platform import check_trace


class ProbeTraceTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = Path(root.name)
        self.hand = "right_ee_joint_state"
        self.cmd = {"left_ee_joint_state": [0.23], self.hand: [0.23]}
        self.state = {"left_ee_joint_state": 0.65, self.hand: 0.65768}
        self.report = SimpleNamespace(actions=[self.cmd], feedback=[dict(self.state)])
        self.actions = [dict(action=dict(self.cmd), step=1, status="executed")]
        self.target = dict(step=1, targets=dict(self.state))

    def verify(self, wire=False):
        (self.directory / "actions.json").write_text(json.dumps(self.actions))
        if not wire:
            (self.directory / "probe_targets.jsonl").write_text(json.dumps(self.target) + "\n")
        return check_trace(self.directory, self.report, wire)

    def test_limited_x5_target_is_valid(self):
        info = self.verify()
        self.assertEqual(info["max_feedback_error"], 0)
        self.assertEqual(info["feedback_verified"], 2)
        self.assertAlmostEqual(info["max_gripper_difference"], 0.42768)
        self.assertEqual(info["largest_command_difference_at"], [1, self.hand])

    def test_bad_command_is_rejected_even_if_feedback_matches(self):
        self.actions[0]["action"][self.hand] = [0.4]
        with self.assertRaisesRegex(AssertionError, "command changed"):
            self.verify()

    def test_feedback_must_match_even_during_limiting(self):
        self.report.feedback[0][self.hand] = 0.23
        with self.assertRaisesRegex(AssertionError, "feedback mismatch"):
            self.verify()

    def test_reject_wrong_step_or_missing_target(self):
        self.target["step"] = 2
        with self.assertRaises(AssertionError):
            self.verify()
        self.target["step"] = 1
        del self.target["targets"][self.hand]
        with self.assertRaises(AssertionError):
            self.verify()

    def test_synthetic_wire_requires_exact_echo(self):
        with self.assertRaisesRegex(AssertionError, "feedback mismatch"):
            self.verify(wire=True)
        self.report.feedback[0] = {key: value[0] for key, value in self.cmd.items()}
        self.assertEqual(self.verify(wire=True)["limited_values"], 0)

    def test_normalizes_position_and_sign(self):
        hands = [
            SimpleNamespace(type="target", gripper_name=k, gripper_scale=(-0.1, 0.1),
                            gripper_move={"sign": sign})
            for k, sign in zip(self.state, (1, -1))
        ]
        manager = SimpleNamespace(
            robot_list=hands,
            process_name=lambda name: name,
            control_manager=SimpleNamespace(get_last_commanded_gripper=lambda i, k: 0.05),
        )
        values = controller_targets(SimpleNamespace(robot_manager=manager))
        self.assertAlmostEqual(values[self.hand], 0.25)
        self.assertAlmostEqual(values["left_ee_joint_state"], 0.75)


if __name__ == "__main__":
    unittest.main()
