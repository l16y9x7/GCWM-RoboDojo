import json
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.models import ExecutionIdentity, ObservationMessage, PolicySession, PolicySessionState, utc_now
from policy_xpolicylab.package.thin_smoke.model import Model
from policy_xpolicylab.src.session_runtime import PolicySessionRuntime
from policy_xpolicylab.src.catalog import discover_packages
from policy_xpolicylab.src.validator import validate_policy_package


PACKAGE_DIR = Path(__file__).parents[1] / "policy_xpolicylab" / "package" / "thin_smoke"


class PolicyXPolicyLabTests(unittest.TestCase):
    def test_catalog_records_timestamp_for_each_completed_check(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "agent"
            package.mkdir()
            with patch(
                "policy_xpolicylab.src.catalog._inspect_package",
                return_value={"policy_id": "agent", "available": True},
            ):
                results = discover_packages(directory, force=True)

        self.assertEqual(len(results), 1)
        self.assertRegex(results[0]["checked_at"], r"^\d{4}-\d{2}-\d{2}T.*Z$")

    def setUp(self):
        self.identity = ExecutionIdentity(
            policy_id="thin-smoke",
            policy_instance_id="instance_test",
            simulation_run_id="sim_test",
            workstation_id="ws_test",
            policy_session_id="session_test",
        )
        self.session = PolicySession(
            "session_test",
            "instance_test",
            PolicySessionState.CREATED,
            self.identity,
            utc_now(),
        )

    def test_package_validator_checks_native_entrypoint(self):
        report = validate_policy_package(PACKAGE_DIR)
        self.assertEqual(report.entrypoint, "model:Model")
        self.assertIn("Model.get_action", report.checks)

    def test_validator_does_not_shadow_external_agent_with_same_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "roboskylar"
            root.mkdir()
            (root / "manifest.json").write_text(json.dumps({
                "policy_name": "roboskylar",
                "interface_name": "xpolicylab.robodojo",
                "interface_version": "v1",
                "entrypoint": "model:Model",
            }), encoding="utf-8")
            (root / "model.py").write_text(
                "from roboskylar.hosts import marker\n"
                "class Model:\n"
                "    def reset(self): pass\n"
                "    def update_obs(self, obs): pass\n"
                "    def get_action(self): return marker\n",
                encoding="utf-8",
            )
            agent = types.ModuleType("roboskylar")
            agent.__path__ = []
            agent.__package__ = "roboskylar"
            hosts = types.ModuleType("roboskylar.hosts")
            hosts.marker = "external-agent"
            with patch.dict(sys.modules, {"roboskylar": agent, "roboskylar.hosts": hosts}):
                report = validate_policy_package(root)
            self.assertEqual(report.package, "roboskylar")

    def test_model_keeps_xpolicylab_action_shape(self):
        model = Model({"action_type": "joint"})
        model.reset()
        model.update_obs({
            "state": {
                "left_arm_joint_state": [0] * 6,
                "left_ee_joint_state": [0],
                "right_arm_joint_state": [0] * 6,
                "right_ee_joint_state": [0],
            }
        })
        actions = model.get_action()
        self.assertEqual(len(actions), 1)
        self.assertIn("left_arm_joint_state", actions[0])

    def test_runtime_separates_observation_from_action_poll(self):
        runtime = PolicySessionRuntime(self.session, Model({}))
        observation = ObservationMessage(
            self.identity,
            1,
            utc_now(),
            {"state": {
                "left_arm_joint_state": [0] * 6,
                "left_ee_joint_state": [0],
                "right_arm_joint_state": [0] * 6,
                "right_ee_joint_state": [0],
            }},
        )
        runtime.handle_observation(observation)
        result = runtime.get_action()
        delivered = result.action
        self.assertEqual(result.kind, "action")
        self.assertEqual(delivered.identity.policy_session_id, "session_test")
        self.assertEqual(delivered.source, "policy_service")
        self.assertIsNotNone(delivered.available_at)
        runtime.end()

    def test_repeated_action_polls_for_same_observation_get_increasing_sequences(self):
        class RepeatedActionModel:
            def update_obs(self, _observation):
                pass

            def get_action(self):
                return [{"arm_joint_state": [0.0]}]

        runtime = PolicySessionRuntime(self.session, RepeatedActionModel())
        runtime.handle_observation(ObservationMessage(
            self.identity, 1, utc_now(), {"state": {}},
        ))

        first = runtime.get_action().action
        second = runtime.get_action().action

        self.assertEqual(first.sequence, 1)
        self.assertEqual(second.sequence, 2)
        self.assertEqual(first.identity.policy_session_id, second.identity.policy_session_id)

    def test_numpy_action_values_are_json_compatible(self):
        class NumpyModel(Model):
            def get_action(self):
                return [{"arm_joint_state": np.array([0.1, 0.2], dtype=np.float32)}]

        runtime = PolicySessionRuntime(self.session, NumpyModel({}))
        runtime.reset()
        observation = ObservationMessage(
            self.identity,
            1,
            utc_now(),
            {"state": {"arm_joint_state": [0.0, 0.0]}},
        )
        runtime.handle_observation(observation)
        action = runtime.get_action().action
        self.assertEqual(len(action.action["arm_joint_state"]), 2)
        self.assertAlmostEqual(action.action["arm_joint_state"][0], 0.1, places=5)
        self.assertAlmostEqual(action.action["arm_joint_state"][1], 0.2, places=5)

    def test_episode_action_queues_keep_two_sessions_isolated(self):
        class FixedActionModel:
            def __init__(self, value):
                self.value = value

            def update_obs(self, _observation):
                pass

            def get_action(self):
                return [{"arm_joint_state": [self.value]}]

        second_identity = replace(
            self.identity,
            simulation_run_id="sim_other",
            workstation_id="ws_other",
            policy_instance_id="instance_other",
            policy_session_id="session_other",
        )
        first = PolicySessionRuntime(self.session, FixedActionModel(1.0))
        second = PolicySessionRuntime(
            PolicySession("session_other", "instance_other", PolicySessionState.CREATED,
                          second_identity, utc_now()),
            FixedActionModel(2.0),
        )
        first.handle_observation(ObservationMessage(
            self.identity, 1, utc_now(), {"state": {}},
        ))
        second.handle_observation(ObservationMessage(
            second_identity, 1, utc_now(), {"state": {}},
        ))

        first_action = first.get_action().action
        second_action = second.get_action().action
        self.assertEqual(first_action.identity.policy_session_id, "session_test")
        self.assertEqual(second_action.identity.policy_session_id, "session_other")
        self.assertEqual(first_action.action["arm_joint_state"], [1.0])
        self.assertEqual(second_action.action["arm_joint_state"], [2.0])


if __name__ == "__main__":
    unittest.main()
