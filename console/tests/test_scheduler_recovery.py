import json
import tempfile
import unittest

from core.models import utc_now
from task_scheduler.service import SchedulerError, SchedulerService


class SchedulerRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = SchedulerService(f"{self.temp.name}/scheduler.sqlite3", node_timeout_s=120)
        self.service.register_policy("policy-test")
        self.node_id = "node-recovery"
        self.pool_id = f"{self.node_id}-gpu-2"
        self.station_id = f"{self.node_id}-gpu-2-ws-01"
        self.node_payload = {
            "node_id": self.node_id,
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "gpu_id": "2",
                "memory_total_mib": 32768, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [],
            }],
            "workstations": [{"workstation_id": self.station_id, "resource_pool_id": self.pool_id}],
        }
        self.service.register_node(self.node_payload)
        self.batch = self.service.create_batch({
            "policy_id": "policy-test", "max_concurrency": 1,
            "task_plan": [{"task_name": "stack_blocks", "seed": 1}],
        })
        self.batch_id = self.batch["batch_id"]
        self.service.start_batch(self.batch_id)
        command = self.service.poll_commands(self.node_id, 0)[0]
        self.command = command
        self.context = {
            **{
                name: command["payload"][name]
                for name in (
                    "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id",
                    "workstation_id", "resource_pool_id", "process_id", "gpu_id", "policy_id",
                    "policy_instance_id", "policy_session_id", "config_version",
                )
                if command["payload"].get(name) is not None
            },
        }
        self._event("command_accepted", command_id=command["command_id"], execution_id=self.context["execution_id"])
        self._event("execution_preparing", execution_id=self.context["execution_id"])
        self._event("execution_started", execution_id=self.context["execution_id"], started_at=utc_now())

    def tearDown(self):
        self.service.close()
        self.temp.cleanup()

    def _event(self, event_type, **payload):
        return self.service.node_event(self.node_id, {
            "event_id": f"event-{event_type}-{payload.get('state', '')}-{payload.get('cleaned', '')}-{len(json.dumps(payload))}",
            "event_type": event_type,
            **self.context,
            **payload,
        })

    def _expire_node(self):
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE nodes SET observed_at='2000-01-01T00:00:00.000Z' WHERE node_id=?", (self.node_id,),
            )
        self.service._sweep_stale_nodes()

    def _reconcile(self, state, cleaned, *, result=None):
        self.service.register_node(self.node_payload)
        command = self.service.poll_commands(self.node_id, 0)[0]
        executions = [{"execution_id": self.context["execution_id"], "state": state, "cleaned": cleaned}]
        if result is not None:
            executions[0]["result"] = result
        return self.service.node_event(self.node_id, {
            "event_id": f"reconciled-{state}-{cleaned}",
            "event_type": "node_reconciled",
            "command_id": command["command_id"],
            "executions": executions,
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [], "observed_at": utc_now(),
            }],
        })

    def test_scene_ready_is_intermediate_and_episode_start_begins_runtime(self):
        with self.service._lock, self.service._db:
            item_row = self.service._item_row(self.batch_id, self.context["item_id"])
            item = json.loads(item_row["item_json"])
            item["state"] = "preparing"
            item["started_at"] = None
            self.service._save_item(item["item_id"], item)
            self.service._db.execute(
                "UPDATE executions SET state='preparing',started_at=NULL WHERE execution_id=?",
                (self.context["execution_id"],),
            )
        self._event("scene_ready", event_id="scene-ready-for-episode-test",
                    execution_id=self.context["execution_id"])
        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(item["state"], "scene_ready")
        self.assertIsNone(item.get("started_at"))

        episode_started_at = "2026-11-24T08:40:00.000Z"
        self._event("execution_started", event_id="episode-start-for-scene-ready-test",
                    execution_id=self.context["execution_id"],
                    started_at=episode_started_at)
        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(item["state"], "running")
        self.assertEqual(item["started_at"], episode_started_at)

    def test_wave_collection_failure_retries_only_after_old_execution_is_released(self):
        self._event("execution_finished", result={
            "success": False,
            "error": {"code": "execution_wave_error", "message": "wave collection timed out"},
        }, duration_seconds=1.0)

        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(item["state"], "queued")
        self.assertTrue(item["retry_pending"])
        self.assertEqual(item["last_error"]["retry_limit"], 3)
        self.assertEqual(self.service.get_batch(self.batch_id)["state"], "running")
        self.assertEqual(self.service.poll_commands(self.node_id, 0), [])

        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now())
        retried = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(retried["state"], "assigned")
        self.assertEqual(retried["attempt_number"], 2)
        self.assertEqual(len(retried["attempts"]), 2)
        self.assertEqual(self.service.poll_commands(self.node_id, 0)[0]["command_type"], "start_execution")

    def test_starting_an_active_batch_again_is_idempotent(self):
        before = self.service.get_batch(self.batch_id)
        started = self.service.start_batch(self.batch_id, "policy-test")
        self.assertEqual(started["items"][0]["execution_id"], before["items"][0]["execution_id"])
        self.assertEqual(self.service.poll_commands(self.node_id, 0), [])

    def test_console_capacity_change_is_available_during_active_batch(self):
        config = self.service.workstation_pool(4)
        self.assertEqual(config["configured"], 4)
        self.assertEqual(
            self.service.workstation_pool_config(self.node_id)["workstations_per_gpu"], 4,
        )
        self.assertEqual(self.service.get_batch(self.batch_id)["state"], "running")

    def test_gpu_override_survives_restart_and_is_scoped_to_its_node(self):
        other_pool = "other-node-gpu-2"
        self.service.register_node({
            "node_id": "other-node", "resource_pools": [
                {**self.node_payload["resource_pools"][0], "resource_pool_id": other_pool},
            ],
            "workstations": [{"workstation_id": f"{other_pool}-ws-01", "resource_pool_id": other_pool}],
        })
        self.service.workstation_pool(5)
        self.service.workstation_pool(2, self.pool_id)
        self.service.close()
        self.service = SchedulerService(f"{self.temp.name}/scheduler.sqlite3", node_timeout_s=120)
        self.assertEqual(self.service.workstation_pool()["pool_sizes"], {self.pool_id: 2, other_pool: 5})
        self.assertEqual(self.service.workstation_pool_config(self.node_id)["pool_sizes"], {self.pool_id: 2})
        self.assertEqual(self.service.workstation_pool_config("other-node")["pool_sizes"], {})
        for size in (False, 0, 31):
            with self.subTest(size=size), self.assertRaises(SchedulerError):
                self.service.workstation_pool(size, other_pool)
        with self.assertRaises(SchedulerError):
            self.service.workstation_pool(4, "other-node-gpu-9")
        self.assertEqual(self.service.workstation_pool(4)["pool_sizes"], {self.pool_id: 2, other_pool: 4})

    def test_accepted_execution_event_refreshes_node_liveness(self):
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE nodes SET observed_at='2000-01-01T00:00:00.000Z' WHERE node_id=?", (self.node_id,),
            )

        self._event("resource_stable", memory_free_mib=24000, observed_at=utc_now())
        node = self.service._db.execute(
            "SELECT observed_at FROM nodes WHERE node_id=?", (self.node_id,),
        ).fetchone()
        self.assertTrue(self.service._fresh(node["observed_at"]))

        self.service._sweep_stale_nodes()
        self.assertEqual(self.service.get_batch(self.batch_id)["state"], "running")
        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "running")

    def test_rejected_execution_event_does_not_refresh_node_liveness(self):
        old_timestamp = "2000-01-01T00:00:00.000Z"
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE nodes SET observed_at=? WHERE node_id=?", (old_timestamp, self.node_id),
            )

        with self.assertRaises(SchedulerError):
            self.service.node_event(self.node_id, {
                "event_id": "unsupported-event",
                "event_type": "unsupported-event",
            })

        node = self.service._db.execute(
            "SELECT observed_at FROM nodes WHERE node_id=?", (self.node_id,),
        ).fetchone()
        self.assertEqual(node["observed_at"], old_timestamp)

    def test_disconnect_quarantines_then_clean_absence_can_resume_as_new_attempt(self):
        self._expire_node()
        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["state"], "paused")
        self.assertEqual(batch["pause_reason"]["code"], "node_heartbeat_timeout")
        self.assertEqual(batch["items"][0]["state"], "running")
        node = self.service.get_node(self.node_id)
        self.assertEqual(node["workstations"][0]["state"], "error")

        self._reconcile("absent", True)
        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["items"][0]["state"], "interrupted")
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "idle")

        resumed = self.service.resume_batch(self.batch_id)
        item = resumed["items"][0]
        self.assertEqual(item["item_id"], self.context["item_id"])
        self.assertEqual(item["attempt_number"], 2)
        self.assertEqual(len(item["attempts"]), 2)
        self.assertEqual(item["attempts"][0]["state"], "interrupted")
        self.assertNotEqual(item["attempts"][0]["execution_id"], item["attempts"][1]["execution_id"])
        self.assertEqual(item["state"], "assigned")

    def test_late_execution_started_is_ignored_until_reconciliation_restores_running_state(self):
        self._expire_node()

        response = self.service.node_event(self.node_id, {
            "event_id": "late-start-after-node-expiry",
            "event_type": "execution_started",
            **self.context,
            "started_at": utc_now(),
        })

        self.assertTrue(response["accepted"])
        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "running")
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "error")

        self._reconcile("running", False)

        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "running")
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "running")

    def test_late_preparing_event_after_expiry_is_acknowledged_without_reviving_item(self):
        self._expire_node()

        response = self.service.node_event(self.node_id, {
            "event_id": "late-preparing-after-node-expiry",
            "event_type": "execution_preparing",
            **self.context,
        })

        self.assertTrue(response["accepted"])
        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "running")
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "error")

    def test_delayed_reconciliation_ignores_execution_released_after_command_was_queued(self):
        self._expire_node()
        self.service.register_node(self.node_payload)
        command = self.service.poll_commands(self.node_id, 0)[0]
        self._event(
            "execution_released", resource_pool_id=self.pool_id,
            memory_free_mib=24000, observed_at=utc_now(),
        )

        response = self.service.node_event(self.node_id, {
            "event_id": "reconcile-after-normal-release",
            "event_type": "node_reconciled",
            "command_id": command["command_id"],
            "executions": [{
                "execution_id": self.context["execution_id"], "state": "absent", "cleaned": True,
            }],
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [], "observed_at": utc_now(),
            }],
        })

        self.assertTrue(response["accepted"])
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "idle")
        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "running")
        command_state = self.service._db.execute(
            "SELECT state FROM commands WHERE command_id=?", (command["command_id"],),
        ).fetchone()["state"]
        self.assertEqual(command_state, "completed")

    def test_reconciliation_ignores_extra_report_for_already_released_execution(self):
        self._expire_node()
        self.service.register_node(self.node_payload)
        command = self.service.poll_commands(self.node_id, 0)[0]
        self._event(
            "execution_released", resource_pool_id=self.pool_id,
            memory_free_mib=24000, observed_at=utc_now(),
        )
        with self.service._lock, self.service._db:
            original = self.service._db.execute(
                "SELECT * FROM assignments WHERE execution_id=?", (self.context["execution_id"],),
            ).fetchone()
            self.service._db.execute(
                "INSERT INTO assignments VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    "assignment-stale", "exec-stale", original["batch_id"], original["item_id"],
                    self.node_id, self.station_id, self.pool_id, "released", original["data_json"],
                ),
            )

        response = self.service.node_event(self.node_id, {
            "event_id": "reconcile-with-extra-released-execution",
            "event_type": "node_reconciled",
            "command_id": command["command_id"],
            "executions": [
                {"execution_id": self.context["execution_id"], "state": "absent", "cleaned": True},
                {"execution_id": "exec-stale", "state": "absent", "cleaned": True},
            ],
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [], "observed_at": utc_now(),
            }],
        })

        self.assertTrue(response["accepted"])
        command_state = self.service._db.execute(
            "SELECT state FROM commands WHERE command_id=?", (command["command_id"],),
        ).fetchone()["state"]
        self.assertEqual(command_state, "completed")

    def test_unknown_execution_stays_isolated_until_cleaning_is_confirmed(self):
        self._expire_node()
        self._reconcile("unknown", False)
        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "running")
        node = self.service.get_node(self.node_id)
        self.assertEqual(node["workstations"][0]["state"], "error")
        self.assertFalse(node["resource_pools"][0]["memory_stable"])
        with self.assertRaises(SchedulerError) as error:
            self.service.resume_batch(self.batch_id)
        self.assertEqual(error.exception.code, "reconciliation_pending")

        self.service.heartbeat(self.node_id, {"resource_pools": [{
            "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
            "memory_stable": True, "active_execution_ids": [],
        }]})
        self.assertEqual(self.service.poll_commands(self.node_id, 0), [])
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE commands SET created_at='2000-01-01T00:00:00.000Z' "
                "WHERE node_id=? AND command_type='reconcile_node'",
                (self.node_id,),
            )
        self.service.heartbeat(self.node_id, {"resource_pools": [{
            "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
            "memory_stable": True, "active_execution_ids": [],
        }]})
        retry_commands = self.service.poll_commands(self.node_id, 0)
        self.assertEqual([command["command_type"] for command in retry_commands], ["reconcile_node"])
        self._reconcile("absent", True)
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "idle")

    def test_policy_session_binding_is_persisted_and_required_on_later_events(self):
        bound = {
            "policy_instance_id": "policy_instance_001",
            "policy_session_id": "policy_session_001",
            "process_id": "container-gpu-2",
            "gpu_id": "2",
        }
        self._event("policy_session_bound", **bound)
        self.context.update(bound)

        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(item["policy_instance_id"], bound["policy_instance_id"])
        self.assertEqual(item["policy_session_id"], bound["policy_session_id"])
        self.assertEqual(item["process_id"], bound["process_id"])
        self.assertEqual(item["gpu_id"], bound["gpu_id"])
        self._event("execution_finished", result={"success": True}, duration_seconds=2.0)
        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "succeeded")

    def test_terminal_result_from_reconciliation_is_not_retried(self):
        self._expire_node()
        result = {"success": True, "source": "robodojo"}
        self._reconcile("succeeded", False, result=result)
        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "succeeded")
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE commands SET created_at='2000-01-01T00:00:00.000Z' "
                "WHERE node_id=? AND command_type='reconcile_node'",
                (self.node_id,),
            )
        self._reconcile("absent", True)
        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["items"][0]["state"], "succeeded")
        self.assertEqual(batch["state"], "completed")

    def test_terminal_unreleased_execution_keeps_station_quarantined_until_release_event(self):
        self._expire_node()
        result = {"success": True, "source": "robodojo_result"}
        self._reconcile("succeeded", False, result=result)

        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["items"][0]["state"], "succeeded")
        self.assertEqual(len(batch["items"][0]["attempts"]), 1)
        node = self.service.get_node(self.node_id)
        self.assertEqual(node["workstations"][0]["state"], "error")
        self.assertFalse(node["resource_pools"][0]["memory_stable"])
        assignment = self.service._db.execute(
            "SELECT state FROM assignments WHERE execution_id=?", (self.context["execution_id"],),
        ).fetchone()
        self.assertEqual(assignment["state"], "expired")

        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now())
        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["items"][0]["state"], "succeeded")
        self.assertEqual(len(batch["items"][0]["attempts"]), 1)
        node = self.service.get_node(self.node_id)
        self.assertEqual(node["workstations"][0]["state"], "idle")
        self.assertTrue(node["resource_pools"][0]["memory_stable"])
        assignment = self.service._db.execute(
            "SELECT state FROM assignments WHERE execution_id=?", (self.context["execution_id"],),
        ).fetchone()
        self.assertEqual(assignment["state"], "released")

    def test_stopped_execution_release_waits_for_a_fresh_stable_gpu_sample(self):
        self._event("execution_stopped", finished_at=utc_now())
        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now())

        node = self.service.get_node(self.node_id)
        self.assertEqual(node["workstations"][0]["state"], "idle")
        self.assertFalse(node["resource_pools"][0]["memory_stable"])

    def test_stale_stabilizing_execution_id_is_cleared_after_stable_sample_and_release(self):
        execution_id = self.context["execution_id"]
        self._event("execution_finished", result={"success": False}, duration_seconds=1.0)
        self._event(
            "execution_released", resource_pool_id=self.pool_id,
            memory_free_mib=24000, observed_at=utc_now(),
        )

        stable_snapshot = {
            "state": "online",
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [],
                "stabilizing_execution_id": execution_id,
            }],
            "workstations": [{
                "workstation_id": self.station_id, "state": "idle",
                "process_id": "container-gpu-2",
            }],
        }
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE pools SET stabilizing_execution_id=? WHERE resource_pool_id=?",
                (execution_id, self.pool_id),
            )
        self.service.retry_item(self.batch_id, self.context["item_id"])

        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(item["state"], "queued")
        self.assertEqual(item["blocked_reason"], "no_stable_resource_pool")

        self.service.heartbeat(self.node_id, stable_snapshot)

        pool = self.service.get_node(self.node_id)["resource_pools"][0]
        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(item["state"], "assigned")
        self.assertEqual(pool["stabilizing_execution_id"], item["execution_id"])
        self.assertNotEqual(pool["stabilizing_execution_id"], execution_id)
        self.assertIsNone(item["blocked_reason"])

    def test_stale_stabilizing_id_is_not_cleared_while_memory_is_unstable(self):
        execution_id = self.context["execution_id"]
        self._event("execution_finished", result={"success": False}, duration_seconds=1.0)
        self._event(
            "execution_released", resource_pool_id=self.pool_id,
            memory_free_mib=24000, observed_at=utc_now(),
        )
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE pools SET stabilizing_execution_id=? WHERE resource_pool_id=?",
                (execution_id, self.pool_id),
            )

        self.service.heartbeat(self.node_id, {
            "state": "online",
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": False, "active_execution_ids": [],
                "stabilizing_execution_id": execution_id,
            }],
        })

        pool = self.service.get_node(self.node_id)["resource_pools"][0]
        self.assertEqual(pool["stabilizing_execution_id"], execution_id)
        self.assertFalse(pool["memory_stable"])

    def test_stop_release_events_converge_when_release_arrives_first(self):
        started_at = self.service.get_batch(self.batch_id)["items"][0]["started_at"]
        self.service.stop_batch(self.batch_id)
        stop_command = self.service.poll_commands(self.node_id, 0)[0]
        for field in (
            "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id",
            "workstation_id", "resource_pool_id", "process_id", "gpu_id", "policy_id",
            "policy_instance_id", "policy_session_id", "config_version",
        ):
            self.assertEqual(stop_command["payload"].get(field), self.context.get(field))
        self._event(
            "execution_released", resource_pool_id=self.pool_id,
            memory_free_mib=24000, observed_at=utc_now(), final_state="stopped",
        )
        finished_at = "2026-11-23T01:00:07.500Z"
        self._event("execution_stopped", finished_at=finished_at, duration_seconds=7.5)

        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["state"], "stopped")
        self.assertEqual(batch["items"][0]["state"], "stopped")
        self.assertEqual(batch["items"][0]["started_at"], started_at)
        self.assertEqual(batch["items"][0]["finished_at"], finished_at)
        self.assertEqual(batch["items"][0]["duration_seconds"], 7.5)
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "idle")
        self.assertFalse(self.service.get_node(self.node_id)["resource_pools"][0]["memory_stable"])
        assignment = self.service._db.execute(
            "SELECT state FROM assignments WHERE execution_id=?", (self.context["execution_id"],),
        ).fetchone()
        self.assertEqual(assignment["state"], "released")

    def test_idle_heartbeat_finishes_stopping_batch_after_release_event_loss(self):
        self.service.stop_batch(self.batch_id)
        self._event("execution_stopped", finished_at=utc_now())

        self.service.heartbeat(self.node_id, {
            "state": "online",
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [],
            }],
            "workstations": [{
                "workstation_id": self.station_id, "state": "idle",
                "process_id": "container-gpu-2",
            }],
        })

        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["state"], "stopped")
        self.assertEqual(batch["items"][0]["state"], "stopped")
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "idle")

    def test_queued_item_exposes_block_reason_and_dispatches_after_node_registration(self):
        temp = tempfile.TemporaryDirectory()
        service = SchedulerService(f"{temp.name}/scheduler.sqlite3")
        try:
            service.register_policy("policy-test")
            batch = service.create_batch({
                "policy_id": "policy-test", "task_plan": [{"task_name": "stack_blocks", "seed": 1}],
            })
            queued = service.start_batch(batch["batch_id"])
            self.assertEqual(queued["items"][0]["state"], "queued")
            self.assertEqual(queued["items"][0]["blocked_reason"], "no_online_workstation")
            service.register_node(self.node_payload)
            dispatched = service.get_batch(batch["batch_id"])
            self.assertEqual(dispatched["items"][0]["state"], "assigned")
            self.assertIsNone(dispatched["items"][0]["blocked_reason"])
        finally:
            service.close()
            temp.cleanup()

    def test_explicit_layout_plan_dispatches_different_seeds_together(self):
        with tempfile.TemporaryDirectory() as temp:
            service = SchedulerService(f"{temp}/scheduler.sqlite3")
            try:
                service.register_policy("policy-test", max_instances_per_gpu=6)
                service.workstation_pool(6)
                stations = [
                    {"workstation_id": f"station-{i}", "resource_pool_id": self.pool_id, "state": "idle"}
                    for i in range(6)
                ]
                service.register_node({**self.node_payload, "workstations": stations})
                combinations = [(seed, layout) for seed in range(3) for layout in range(5)]
                batch = service.create_batch({
                    "policy_id": "policy-test",
                    "task_plan": [
                        {"task_name": "stack_blocks", "seed": seed, "layout_id": layout}
                        for seed, layout in combinations
                    ],
                })
                self.assertEqual([(item["seed"], item["layout_id"]) for item in batch["items"]], combinations)
                service.start_batch(batch["batch_id"])
                commands = [c["payload"] for c in service.poll_commands(self.node_id, 0)]
                self.assertEqual(sorted((p["seed"], p["layout_id"]) for p in commands), combinations[:6])
                self.assertEqual({p["target_wave_size"] for p in commands}, {6})
                self.assertEqual(len({p["workstation_id"] for p in commands}), 6)
            finally:
                service.close()

    def test_dispatches_full_30_slot_wave_in_one_poll(self):
        temp = tempfile.TemporaryDirectory()
        service = SchedulerService(f"{temp.name}/scheduler.sqlite3")
        try:
            service.register_policy("policy-test", max_instances_per_gpu=30)
            service.workstation_pool(30)
            stations = [
                {"workstation_id": f"{self.node_id}-gpu-2-ws-{index:02d}",
                 "resource_pool_id": self.pool_id, "state": "idle"}
                for index in range(1, 31)
            ]
            service.register_node({**self.node_payload, "workstations": stations})
            batch = service.create_batch({
                "policy_id": "policy-test",
                "task_plan": [{"task_name": "stack_blocks", "seed": 1, "repeat_count": 30}],
            })

            started = service.start_batch(batch["batch_id"])
            self.assertEqual(sum(item["state"] == "assigned" for item in started["items"]), 30)
            self.assertEqual(sum(item["state"] == "queued" for item in started["items"]), 0)
            commands = service.poll_commands(self.node_id, 0)
            self.assertEqual(len(commands), 30)
            self.assertEqual({command["payload"]["target_wave_size"] for command in commands}, {30})
        finally:
            service.close()
            temp.cleanup()

    def test_degraded_node_and_unavailable_workstation_are_not_allocated(self):
        temp = tempfile.TemporaryDirectory()
        service = SchedulerService(f"{temp.name}/scheduler.sqlite3")
        try:
            service.register_policy("policy-test")
            payload = {
                **self.node_payload,
                "state": "degraded",
                "metadata": {"runtime_ready": False, "runtime_error": "runtime unavailable"},
                "workstations": [{
                    "workstation_id": self.station_id,
                    "resource_pool_id": self.pool_id,
                    "state": "error",
                }],
            }
            service.register_node(payload)
            batch = service.create_batch({
                "policy_id": "policy-test", "task_plan": [{"task_name": "stack_blocks", "seed": 1}],
            })
            queued = service.start_batch(batch["batch_id"])
            self.assertEqual(queued["items"][0]["state"], "queued")
            node = service.get_node(self.node_id)
            self.assertEqual(node["state"], "degraded")
            self.assertFalse(node["metadata"]["runtime_ready"])

            service.heartbeat(self.node_id, {
                "state": "online",
                "metadata": {"runtime_ready": True},
                "resource_pools": [{
                    "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                    "memory_stable": True, "active_execution_ids": [],
                }],
                "workstations": [{"workstation_id": self.station_id, "state": "idle"}],
            })
            self.assertEqual(service.get_batch(batch["batch_id"])["items"][0]["state"], "assigned")
        finally:
            service.close()
            temp.cleanup()

    def test_reregister_refreshes_unoccupied_station_state(self):
        payload = {
            **self.node_payload,
            "workstations": [
                *self.node_payload["workstations"],
                {"workstation_id": f"{self.node_id}-gpu-2-ws-02", "resource_pool_id": self.pool_id, "state": "idle"},
            ],
        }
        self.service.register_node(payload)
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE workstations SET state='error' WHERE workstation_id=?",
                (f"{self.node_id}-gpu-2-ws-02",),
            )
        recovered = self.service.register_node(payload)
        station = next(item for item in recovered["workstations"] if item["workstation_id"].endswith("ws-02"))
        self.assertEqual(station["state"], "idle")

    def test_reregister_prunes_resources_removed_from_node_snapshot(self):
        temp = tempfile.TemporaryDirectory()
        service = SchedulerService(f"{temp.name}/scheduler.sqlite3")
        try:
            old_payload = {
                "node_id": self.node_id,
                "resource_pools": [{
                    "resource_pool_id": f"{self.node_id}-gpu-2", "gpu_id": "2",
                    "memory_total_mib": 32768, "memory_free_mib": 24000,
                    "memory_stable": True, "active_execution_ids": [],
                }],
                "workstations": [{
                    "workstation_id": f"{self.node_id}-gpu-2-ws-01",
                    "resource_pool_id": f"{self.node_id}-gpu-2",
                    "state": "idle",
                }],
            }
            service.register_node(old_payload)
            payload = {
                "node_id": self.node_id,
            "resource_pools": [{
                "resource_pool_id": f"{self.node_id}-gpu-3", "gpu_id": "3",
                "memory_total_mib": 32768, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [],
            }],
            "workstations": [{
                "workstation_id": f"{self.node_id}-gpu-3-ws-01",
                "resource_pool_id": f"{self.node_id}-gpu-3",
                "state": "idle",
            }],
            }
            node = service.register_node(payload)
            self.assertEqual([item["gpu_id"] for item in node["resource_pools"]], ["3"])
            self.assertEqual([item["workstation_id"] for item in node["workstations"]], [
                f"{self.node_id}-gpu-3-ws-01",
            ])
        finally:
            service.close()
            temp.cleanup()

    def test_node_snapshot_only_exposes_shared_workstation_fields(self):
        with self.service._lock, self.service._db:
            self.service._db.execute("ALTER TABLE workstations ADD COLUMN container_name TEXT")
            self.service._db.execute(
                "UPDATE workstations SET container_name='temporary-name' WHERE workstation_id=?",
                (self.station_id,),
            )

        station = self.service.get_node(self.node_id)["workstations"][0]
        self.assertIsNone(station["process_id"])
        self.assertNotIn("container_name", station)

    def test_degraded_node_without_gpu_samples_can_register_then_recover(self):
        temp = tempfile.TemporaryDirectory()
        service = SchedulerService(f"{temp.name}/scheduler.sqlite3")
        try:
            service.register_node({
                "node_id": self.node_id,
                "state": "degraded",
                "metadata": {"gpu_error": "nvidia-smi unavailable"},
                "resource_pools": [],
                "workstations": [],
            })
            self.assertEqual(service.get_node(self.node_id)["state"], "degraded")
            recovered = service.register_node(self.node_payload)
            self.assertEqual(recovered["state"], "online")
            self.assertEqual(len(recovered["resource_pools"]), 1)
            self.assertEqual(recovered["workstations"][0]["state"], "idle")
        finally:
            service.close()
            temp.cleanup()

    def test_gpu_memory_failure_pauses_and_degrades_two_slots_then_retries_after_release(self):
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "INSERT INTO settings(setting_key,setting_value,updated_at) VALUES('workstation_pool_size','4',?)",
                (utc_now(),),
            )
        stations = [
            {"workstation_id": f"{self.node_id}-gpu-2-ws-{index:02d}",
             "resource_pool_id": self.pool_id, "state": "idle"}
            for index in range(1, 5)
        ]
        self.service.register_node({**self.node_payload, "workstations": stations})
        self._event("execution_finished", result={
            "success": False,
            "error": {"code": "gpu_memory_exhausted", "message": "ERROR_OUT_OF_DEVICE_MEMORY"},
        }, duration_seconds=1.0)

        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["state"], "paused")
        self.assertEqual(batch["items"][0]["state"], "queued")
        self.assertTrue(batch["items"][0]["retry_pending"])
        self.assertEqual(batch["pause_reason"]["code"], "gpu_memory_exhausted")
        pool = self.service.get_node(self.node_id)["resource_pools"][0]
        self.assertEqual(pool["degraded_slots"], 2)
        blocked = [station for station in self.service.get_node(self.node_id)["workstations"]
                   if station.get("availability_reason")]
        self.assertEqual(len(blocked), 2)

        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now())
        resumed = self.service.resume_batch(self.batch_id)
        self.assertEqual(resumed["items"][0]["attempt_number"], 2)
        next_commands = self.service.poll_commands(self.node_id, 0)
        self.assertEqual(next_commands[0]["command_type"], "start_execution")

    def test_nvml_failure_does_not_reduce_capacity_and_requires_healthy_manual_resume(self):
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "INSERT INTO settings(setting_key,setting_value,updated_at) VALUES('workstation_pool_size','4',?)",
                (utc_now(),),
            )
        stations = [
            {"workstation_id": f"{self.node_id}-gpu-2-ws-{index:02d}",
             "resource_pool_id": self.pool_id, "state": "idle"}
            for index in range(1, 5)
        ]
        self.service.register_node({**self.node_payload, "workstations": stations})
        self._event("execution_finished", result={
            "success": False,
            "error": {"code": "gpu_unavailable", "message": "NVML_ERROR_UNKNOWN"},
        }, duration_seconds=1.0)
        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now())
        node = self.service.get_node(self.node_id)
        self.assertEqual(node["resource_pools"][0]["degraded_slots"], 0)
        self.assertFalse(node["resource_pools"][0]["gpu_available"])
        with self.assertRaises(SchedulerError) as error:
            self.service.resume_batch(self.batch_id)
        self.assertEqual(error.exception.code, "resource_unavailable")

        for index in range(3):
            self.service.heartbeat(self.node_id, {
                "state": "online",
                "resource_pools": [{
                    "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                    "memory_stable": True, "gpu_available": True, "active_execution_ids": [],
                }],
                "workstations": stations,
            })
        resumed = self.service.resume_batch(self.batch_id)
        self.assertEqual(resumed["items"][0]["attempt_number"], 2)

    def test_stopped_batch_failed_item_can_be_retried_only_after_gpu_is_healthy(self):
        self._event("execution_finished", result={
            "success": False,
            "error": {"code": "simulation_lifecycle_incomplete", "message": "GPU driver unavailable"},
        }, duration_seconds=1.0)
        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now())
        with self.service._lock, self.service._db:
            assignments = self.service._db.execute(
                "SELECT execution_id,state FROM assignments WHERE batch_id=?", (self.batch_id,),
            ).fetchall()
            self.assertTrue(all(assignment["state"] == "released" for assignment in assignments), assignments)
            self.service._db.execute("UPDATE batches SET state='stopped' WHERE batch_id=?", (self.batch_id,))
        self.service.heartbeat(self.node_id, {
            "state": "online",
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": True, "gpu_available": False,
                "gpu_error": "NVML_ERROR_UNKNOWN", "active_execution_ids": [],
            }],
            "workstations": [{
                "workstation_id": self.station_id, "resource_pool_id": self.pool_id, "state": "idle",
            }],
        })

        with self.assertRaises(SchedulerError) as error:
            self.service.retry_item(self.batch_id, self.context["item_id"])
        self.assertEqual(error.exception.code, "resource_unavailable")

        for _ in range(3):
            self.service.heartbeat(self.node_id, {
                "state": "online",
                "resource_pools": [{
                    "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                    "memory_stable": True, "gpu_available": True, "active_execution_ids": [],
                }],
                "workstations": [{
                    "workstation_id": self.station_id, "resource_pool_id": self.pool_id, "state": "idle",
                }],
            })
        retried = self.service.retry_item(self.batch_id, self.context["item_id"])
        self.assertEqual(retried["items"][0]["attempt_number"], 2)
        self.assertEqual(retried["items"][0]["state"], "assigned")

    def test_resume_retries_failed_items_before_unassigned_items(self):
        with self.service._lock, self.service._db:
            original_row = self.service._item_row(self.batch_id, self.context["item_id"])
            next_item = json.loads(original_row["item_json"])
            next_item.update({
                "item_id": f"{self.batch_id}_item_0002", "state": "queued",
                "attempt_number": 0, "execution_id": None, "simulation_run_id": None,
                "workstation_id": None, "result": None, "last_error": None,
            })
            self.service._db.execute(
                "INSERT INTO items(item_id,batch_id,ordinal,state,item_json) VALUES(?,?,?,?,?)",
                (next_item["item_id"], self.batch_id, 1, "queued", json.dumps(next_item)),
            )

        self._event("execution_finished", result={
            "success": False,
            "error": {"code": "simulation_lifecycle_incomplete", "message": "old runtime failure"},
        }, duration_seconds=1.0)
        self.service.stop_batch(self.batch_id)
        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now())
        with self.service._lock, self.service._db:
            assignments = self.service._db.execute(
                "SELECT execution_id,state FROM assignments WHERE batch_id=?", (self.batch_id,),
            ).fetchall()
            self.assertTrue(all(assignment["state"] == "released" for assignment in assignments), assignments)
        self.assertEqual(self.service.get_batch(self.batch_id)["state"], "stopped")

        resumed = self.service.resume_batch(self.batch_id)
        self.assertEqual(resumed["items"][0]["item_id"], self.context["item_id"])
        self.assertEqual(resumed["items"][0]["state"], "assigned")
        self.assertEqual(resumed["items"][0]["attempt_number"], 2)
        self.assertEqual(resumed["items"][1]["state"], "queued")


if __name__ == "__main__":
    unittest.main()
