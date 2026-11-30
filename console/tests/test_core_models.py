import unittest

from core.models import (
    ActionMessage,
    ExecutionIdentity,
    EventEnvelope,
    GPUResourceSample,
    ModelValidationError,
    NodeSnapshot,
    NodeState,
    PolicySession,
    PolicySessionState,
    SampleEnvelope,
    SampleKind,
    TaskExecution,
    TaskState,
    WorkstationState,
    utc_now,
)
from core.codec import decode_action, decode_event, decode_policy_definition
from core.models import PolicyDefinition
from core.scheduling import AllocationMode, Batch, BatchState, ItemState, TaskItem, TaskPlanItem


class CoreModelTests(unittest.TestCase):
    def setUp(self):
        self.identity = ExecutionIdentity(
            batch_id="batch_001",
            item_id="batch_001_item_0001",
            execution_id="batch_001_r001",
            simulation_run_id="sim_001",
            node_id="node_63",
            resource_pool_id="node_63-gpu-2",
            workstation_id="gpu2-ws-01",
            gpu_id="gpu-2",
            policy_id="policy-001",
            policy_instance_id="policy-instance-001",
            policy_session_id="policy-session-001",
        )

    def test_identity_and_action_are_json_compatible(self):
        message = ActionMessage(self.identity, 1, "joint", {"arm": [0.1]}, utc_now())
        encoded = message.to_dict()
        self.assertEqual(encoded["schema_version"], "v1")
        self.assertEqual(encoded["identity"]["simulation_run_id"], "sim_001")
        self.assertEqual(encoded["sequence"], 1)
        self.assertEqual(encoded["source"], "policy_service")
        self.assertEqual(decode_action(encoded), message)

    def test_action_requires_session_identity(self):
        with self.assertRaises(ModelValidationError):
            ActionMessage(
                ExecutionIdentity(simulation_run_id="sim_001", workstation_id="ws"),
                1,
                "joint",
                {},
                utc_now(),
            )

    def test_session_identity_cannot_be_crossed(self):
        with self.assertRaises(ModelValidationError):
            PolicySession(
                "session-001",
                "instance-001",
                PolicySessionState.CREATED,
                ExecutionIdentity(
                    simulation_run_id="sim_001",
                    workstation_id="ws",
                    policy_id="policy-001",
                    policy_instance_id="instance-001",
                    policy_session_id="other",
                ),
                utc_now(),
            )

    def test_node_rejects_sample_from_another_node(self):
        sample = GPUResourceSample("node_other", "gpu-2", utc_now(), 32768, 100, 32700)
        with self.assertRaises(ModelValidationError):
            NodeSnapshot("node_63", NodeState.ONLINE, utc_now(), (sample,))

    def test_task_requires_execution_identity(self):
        with self.assertRaises(ModelValidationError):
            TaskExecution(
                ExecutionIdentity(item_id="item_1"),
                "stack_blocks",
                0,
                TaskState.QUEUED,
            )

    def test_event_and_sample_use_the_same_identity(self):
        event = EventEnvelope.create("episode_started", "robodojo", self.identity)
        sample = SampleEnvelope("sample_1", SampleKind.SCORE, self.identity, utc_now(), {"score": 0.5})
        self.assertEqual(event.to_dict()["identity"]["item_id"], sample.to_dict()["identity"]["item_id"])
        self.assertEqual(decode_event(event.to_dict()), event)
        self.assertEqual(WorkstationState.RUNNING.value, "running")

    def test_policy_identity_round_trips_with_canonical_names(self):
        encoded = self.identity.to_dict()
        self.assertEqual(encoded["policy_id"], "policy-001")
        self.assertEqual(encoded["policy_instance_id"], "policy-instance-001")
        self.assertNotIn("strategy_id", encoded)
        definition = PolicyDefinition("policy-001", "thin-smoke")
        self.assertEqual(decode_policy_definition(definition.to_dict()), definition)

    def test_task_item_carries_policy_identity_separately_from_execution_binding(self):
        item = TaskItem(
            "batch_001", "batch_001_item_0001", "stack_blocks", "policy-001", 1, 1,
            ItemState.QUEUED, utc_now(),
        )
        self.assertEqual(item.to_dict()["policy_id"], "policy-001")
        self.assertIsNone(item.to_dict()["policy_session_id"])

    def test_batch_model_validates_schedule_configuration(self):
        batch = Batch(
            "batch_001", "smoke", None, AllocationMode.AUTO,
            BatchState.DRAFT, utc_now(), (TaskPlanItem("stack_blocks", 1, 2),), 8192, utc_now(),
        )
        self.assertEqual(batch.to_dict()["allocation_mode"], "auto")
        self.assertIsNone(batch.to_dict()["policy_id"])
        with self.assertRaises(ModelValidationError):
            Batch(
                "batch_002", "invalid", "policy_001", AllocationMode.AUTO,
                BatchState.DRAFT, utc_now(), (), 8192, utc_now(),
            )


if __name__ == "__main__":
    unittest.main()
