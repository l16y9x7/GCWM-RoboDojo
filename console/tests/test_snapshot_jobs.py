import tempfile
import unittest
from contextlib import closing
from uuid import uuid4

from result_store import ResultStore
from task_scheduler import snapshot_jobs
from task_scheduler.service import SchedulerService


class SnapshotQueueTests(unittest.TestCase):
    def test_waits_for_release_then_uses_assigned_gpu_without_policy(self):
        with tempfile.TemporaryDirectory() as root, closing(SchedulerService(root + "/scheduler.db")) as service:
            store = ResultStore(root)
            service.register_policy("test-policy")
            plan = [{"task_name": "stack_blocks", "seed": 0}]
            normal = service.create_batch({"task_plan": plan, "policy_id": "test-policy"})
            service.start_batch(normal["batch_id"])
            request = {"mode": "physical", "snapshot": {"task": "stack_blocks", "layout": 1, "seed": 0,
                       "command": {"cell": 2}, "robots": {"arm": {}}, "objects": {}}}
            job = snapshot_jobs.submit(service, store, request)["job"]
            self.assertEqual(snapshot_jobs.access(service, store, job)["status"], "queued")
            node = {"node_id": "sim", "metadata": {"runtime": {"snapshot_jobs": True}},
                    "resource_pools": [{"resource_pool_id": "sim-gpu-1", "gpu_id": "1",
                        "memory_total_mib": 32768, "memory_free_mib": 24000, "memory_stable": True}],
                    "workstations": [{"workstation_id": "sim-gpu-1-ws-01", "resource_pool_id": "sim-gpu-1"}]}
            service.register_node(node)
            def take():
                command, = service.poll_commands("sim", 0)
                event(command["payload"], "command_accepted", command_id=command["command_id"])
                return command["payload"]
            def event(payload, kind, **data):
                service.node_event("sim", {**payload, "event_type": kind, "event_id": uuid4().hex, **data})
            first = take()
            self.assertEqual(first["batch_id"], normal["batch_id"])
            event(first, "execution_preparing")
            event(first, "execution_finished", result={"success": True})
            self.assertEqual(snapshot_jobs.access(service, store, job)["status"], "queued")
            heartbeat = {"resource_pools": node["resource_pools"], "metadata": {"runtime": {}}}
            service.heartbeat("sim", heartbeat)
            event(first, "execution_released", memory_free_mib=24000)
            self.assertEqual(snapshot_jobs.access(service, store, job)["status"], "queued")
            service.heartbeat("sim", {**heartbeat, "metadata": node["metadata"]})
            restore = take()
            self.assertEqual((restore["snapshot_job"], restore["gpu_id"], restore["policy_id"]), (job, "1", None))
            self.assertEqual(snapshot_jobs.access(service, store, job, "request"), request)
            event(restore, "execution_preparing")
            event(restore, "execution_started")
            snapshot_jobs.access(service, store, job, "output", {
                "simulation_run_id": restore["simulation_run_id"], "state": request["snapshot"],
                "outcome": {"report": {"method": "physical"}}})
            event(restore, "execution_finished", result={"success": True})
            event(restore, "execution_released", memory_free_mib=24000)
            self.assertEqual(snapshot_jobs.access(service, store, job)["status"], "completed")
            self.assertEqual(snapshot_jobs.access(service, store, job, "state"), request["snapshot"])
            self.assertEqual(service.get_node("sim")["workstations"][0]["state"], "idle")
