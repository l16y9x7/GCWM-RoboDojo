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
                    started_at=episode_started_at, step_limit=800)
        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(item["state"], "running")
        self.assertEqual(item["started_at"], episode_started_at)
        self.assertEqual(item["step_limit"], 800)

    def test_execution_failed_is_an_exception_and_can_be_retried_after_release(self):
        error = {"code": "policy_exchange_failed", "message": "policy request disconnected"}
        self._event("execution_failed", error=error, result={"success": False, "error": error},
                    finished_at=utc_now(), duration_seconds=2.5)

        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertEqual(item["state"], "exception")
        self.assertEqual(item["last_error"], error)
        self.assertEqual(self.service.get_batch(self.batch_id)["state"], "running")

        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now(),
                    final_state="exception")
        self.assertEqual(self.service.get_batch(self.batch_id)["state"], "completed")
        retried = self.service.retry_item(self.batch_id, item["item_id"])
        self.assertIn(retried["items"][0]["state"], {"assigned", "queued"})

    def test_running_item_reports_live_duration_from_episode_start(self):
        started_at = "2026-12-02T00:00:00.000Z"
        with self.service._lock, self.service._db:
            row = self.service._item_row(self.batch_id, self.context["item_id"])
            item = json.loads(row["item_json"])
            item["state"] = "running"
            item["started_at"] = started_at
            item["duration_seconds"] = None
            self.service._save_item(item["item_id"], item)

        item = self.service.get_batch(self.batch_id)["items"][0]
        self.assertGreater(item["duration_seconds"], 0)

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
        for size in (False, -1, 31):
            with self.subTest(size=size), self.assertRaises(SchedulerError):
                self.service.workstation_pool(size, other_pool)
        with self.assertRaises(SchedulerError):
            self.service.workstation_pool(4, "other-node-gpu-9")
        self.assertEqual(self.service.workstation_pool(4)["pool_sizes"], {self.pool_id: 2, other_pool: 4})
        self.service.workstation_pool(0, other_pool)
        self.assertEqual(self.service.workstation_pool_config("other-node")["pool_sizes"], {other_pool: 0})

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

    def test_disconnect_keeps_batch_running_then_lost_execution_can_be_retried(self):
        self._expire_node()
        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["state"], "running")
        self.assertNotIn("pause_reason", batch)
        self.assertEqual(batch["items"][0]["state"], "running")
        node = self.service.get_node(self.node_id)
        self.assertEqual(node["workstations"][0]["state"], "error")

        self._reconcile("absent", True)
        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["items"][0]["state"], "exception")
        self.assertEqual(self.service.get_node(self.node_id)["workstations"][0]["state"], "idle")

        retried = self.service.retry_item(self.batch_id, batch["items"][0]["item_id"])
        item = retried["items"][0]
        self.assertEqual(item["item_id"], self.context["item_id"])
        self.assertEqual(item["attempt_number"], 2)
        self.assertEqual(len(item["attempts"]), 2)
        self.assertEqual(item["attempts"][0]["state"], "exception")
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
        self.assertEqual(self.service.get_batch(self.batch_id)["state"], "running")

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

    def test_node_stopped_execution_becomes_resumable_only_after_release(self):
        self._event("execution_stopped", finished_at=utc_now(), duration_seconds=110.0)

        # A stopped item can still own a worker while the node cleans it up.
        status = self.service.batch_status(self.batch_id)
        self.assertEqual(status["batch_state"], "running")
        self.assertEqual(status["active_execution_count"], 1)
        self.assertEqual(self.service.poll_commands(self.node_id, 0), [])

        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now(),
                    final_state="stopped")
        status = self.service.batch_status(self.batch_id)
        self.assertEqual(status["batch_state"], "stopped")
        self.assertEqual(status["status"], "stopped")
        self.assertFalse(status["is_running"])
        self.assertEqual(status["active_execution_count"], 0)
        self.assertEqual(self.service.poll_commands(self.node_id, 0), [])

        self.service.heartbeat(self.node_id, {
            "state": "online",
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [],
            }],
        })
        resumed = self.service.resume_batch(self.batch_id)
        self.assertEqual(resumed["items"][0]["state"], "assigned")
        self.assertEqual(resumed["items"][0]["attempt_number"], 2)
        self.assertNotEqual(resumed["items"][0]["execution_id"], self.context["execution_id"])
        self.assertEqual(resumed["items"][0]["attempts"][0]["state"], "stopped")

    def test_poll_repairs_legacy_queued_batch_with_only_resumable_work(self):
        self._event("execution_stopped", finished_at=utc_now())
        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now(),
                    final_state="stopped")
        for item_state, expected_batch_state in (("stopped", "stopped"), ("interrupted", "paused")):
            with self.subTest(item_state=item_state):
                with self.service._lock, self.service._db:
                    item = json.loads(self.service._item_row(self.batch_id, self.context["item_id"])["item_json"])
                    item["state"] = item_state
                    self.service._save_item(item["item_id"], item)
                    # Simulate the state persisted before the scheduler fix.
                    self.service._db.execute(
                        "UPDATE batches SET state='queued' WHERE batch_id=?", (self.batch_id,),
                    )
                self.assertEqual(self.service.poll_commands(self.node_id, 0), [])
                status = self.service.batch_status(self.batch_id)
                self.assertEqual(status["batch_state"], expected_batch_state)
                self.assertFalse(status["is_running"])
                self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["attempt_number"], 1)

    def test_stopped_item_does_not_block_queued_sibling(self):
        with self.service._lock, self.service._db:
            sibling = json.loads(self.service._item_row(self.batch_id, self.context["item_id"])["item_json"])
            sibling.update({
                "item_id": f"{self.batch_id}_item_0002", "state": "queued",
                "attempt_number": 0, "execution_id": None, "simulation_run_id": None,
                "workstation_id": None, "started_at": None,
            })
            self.service._db.execute(
                "INSERT INTO items(item_id,batch_id,ordinal,state,item_json) VALUES(?,?,?,?,?)",
                (sibling["item_id"], self.batch_id, 1, "queued", json.dumps(sibling)),
            )
        self._event("execution_stopped", finished_at=utc_now())
        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now(),
                    final_state="stopped")

        batch = self.service.get_batch(self.batch_id)
        self.assertEqual(batch["state"], "queued")
        self.assertEqual([item["state"] for item in batch["items"]], ["stopped", "queued"])
        self.service.heartbeat(self.node_id, {
            "state": "online",
            "resource_pools": [{
                "resource_pool_id": self.pool_id, "memory_free_mib": 24000,
                "memory_stable": True, "active_execution_ids": [],
            }],
        })
        command = self.service.poll_commands(self.node_id, 0)[0]
        self.assertEqual(command["payload"]["item_id"], sibling["item_id"])
        self.assertEqual(self.service.get_batch(self.batch_id)["items"][0]["state"], "stopped")

    def test_stopped_execution_release_preserves_explicit_pause(self):
        with self.service._lock, self.service._db:
            self.service._set_batch_state(self.batch_id, "paused")
        self._event("execution_stopped", finished_at=utc_now())
        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now(),
                    final_state="stopped")
        self.assertEqual(self.service.get_batch(self.batch_id)["state"], "paused")
        self.assertEqual(self.service.poll_commands(self.node_id, 0), [])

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

    def test_gpu_memory_failure_degrades_one_slot_and_retries_without_manual_resume(self):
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
        self.assertEqual(batch["state"], "running")
        self.assertEqual(batch["items"][0]["state"], "queued")
        self.assertTrue(batch["items"][0]["retry_pending"])
        pool = self.service.get_node(self.node_id)["resource_pools"][0]
        self.assertEqual(pool["degraded_slots"], 1)
        blocked = [station for station in self.service.get_node(self.node_id)["workstations"]
                   if station.get("availability_reason")]
        self.assertEqual(len(blocked), 1)

        self._event("execution_released", memory_free_mib=24000, observed_at=utc_now())
        retried = self.service.get_batch(self.batch_id)
        self.assertEqual(retried["items"][0]["attempt_number"], 2)
        self.assertEqual(retried["items"][0]["state"], "assigned")
        next_commands = self.service.poll_commands(self.node_id, 0)
        self.assertEqual(next_commands[0]["command_type"], "start_execution")

    def test_gpu_capacity_recovers_after_three_stable_samples_above_failure_reserve(self):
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
        pool_row = self.service._db.execute(
            "SELECT * FROM pools WHERE resource_pool_id=?", (self.pool_id,),
        ).fetchone()
        self.service._quarantine_resource_failure(pool_row, "gpu_memory_exhausted", "repeat OOM", self.batch_id)
        for _ in range(3):
            self.service.heartbeat(self.node_id, self.node_payload | {"workstations": stations})

        pool = self.service.get_node(self.node_id)["resource_pools"][0]
        self.assertEqual(pool["degraded_slots"], 1)
        for _ in range(3):
            self.service.heartbeat(self.node_id, self.node_payload | {"workstations": stations})
        pool = self.service.get_node(self.node_id)["resource_pools"][0]
        self.assertEqual(pool["degraded_slots"], 0)
        self.assertTrue(all(station.get("availability_reason") is None
                            for station in self.service.get_node(self.node_id)["workstations"]))

    def test_warm_resident_pool_reuses_its_startup_memory(self):
        self._event("execution_finished", result={"success": True})
        self._event("execution_released", memory_free_mib=10000, observed_at=utc_now())
        pool = {**self.node_payload["resource_pools"][0], "gpu_id": "GPU-test-uuid", "memory_free_mib": 10000}
        runtime = {"resident_stations": True, "warm_worker_pools": []}
        snapshot = {"resource_pools": [pool], "metadata": {"runtime": runtime},
                    "workstations": [{**self.node_payload["workstations"][0], "state": "idle"}]}
        self.service.heartbeat(self.node_id, snapshot)
        batch = self.service.create_batch({"policy_id": "policy-test", "gpu_safety_reserve_mib": 8192,
                                           "task_plan": [{"task_name": "stack_bowls", "seed": 0}]})
        batch_id = batch["batch_id"]
        self.service.start_batch(batch_id)
        self.assertEqual(self.service.get_batch(batch_id)["items"][0]["state"], "queued")
        runtime["warm_worker_pools"] = [self.pool_id]
        self.service.heartbeat(self.node_id, snapshot)
        self.assertEqual(self.service.get_batch(batch_id)["items"][0]["state"], "assigned")

    def test_startup_memory_budget_limits_admitted_distinct_task_groups(self):
        temp = tempfile.TemporaryDirectory()
        service = SchedulerService(f"{temp.name}/scheduler.sqlite3", default_safety_reserve_mib=8192)
        try:
            service.register_policy("policy-budget")
            node_id = "node-budget"
            pool_id = f"{node_id}-gpu-0"
            stations = [
                {"workstation_id": f"{node_id}-gpu-0-ws-{index:02d}",
                 "resource_pool_id": pool_id}
                for index in range(1, 6)
            ]
            service.register_node({
                "node_id": node_id,
                "resource_pools": [{
                    "resource_pool_id": pool_id, "gpu_id": "0", "memory_total_mib": 32768,
                    "memory_free_mib": 24000, "memory_stable": True, "active_execution_ids": [],
                }],
                "workstations": stations,
            })
            service.workstation_pool(5)
            batch = service.create_batch({
                "policy_id": "policy-budget", "gpu_safety_reserve_mib": 8192,
                "task_plan": [
                    {"task_name": task, "seed": 1}
                    for task in ("stack_blocks", "hang_mugs", "cover_blocks", "align_blocks", "build_tower")
                ],
            })
            service.start_batch(batch["batch_id"])

            assigned = [item for item in service.get_batch(batch["batch_id"])["items"]
                        if item["state"] == "assigned"]
            queued = [item for item in service.get_batch(batch["batch_id"])["items"]
                      if item["state"] == "queued"]
            self.assertEqual(len(assigned), 3)
            self.assertEqual(len(queued), 2)
        finally:
            service.close()
            temp.cleanup()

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


class SceneRoutingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = SchedulerService(f"{tmp.name}/scheduler.sqlite3")
        self.addCleanup(self.service.close)
        self.service.register_policy("policy")
        self.service.workstation_pool(2)

    def snapshot(self, active):
        pools, stations, worlds = [], [], {}
        for gpu, busy in enumerate(active):
            pool = f"node-gpu-{gpu}"
            pools.append({"resource_pool_id": pool, "gpu_id": str(gpu), "memory_total_mib": 32768,
                          "memory_free_mib": 24000, "memory_stable": True,
                          "active_execution_ids": [f"peer-{gpu}"] if busy else []})
            for slot in ("01", "02"):
                stations.append({"resource_pool_id": pool, "workstation_id": f"{pool}-ws-{slot}",
                                 "state": "running" if busy and slot == "01" else "idle"})
            key = f"scene-{gpu}"
            worlds[pool] = {"phase": "ready", "capacity": 2, "slots": {f"{pool}-ws-02": key},
                            "layouts": {key: [f"stack_bowls:0:{gpu}"]}}
        return {"node_id": "node", "resource_pools": pools, "workstations": stations,
                "metadata": {"runtime": {"resident_stations": True, "warm_worker_pools": list(worlds),
                                         "scene_routing": worlds}}}

    def start(self, *layouts):
        batch = self.service.create_batch({"policy_id": "policy", "task_plan": [
            {"task_name": "stack_bowls", "seed": 0, "layout_id": lid} for lid in layouts]})
        return self.service.start_batch(batch["batch_id"])

    def start_tasks(self, *tasks):
        batch = self.service.create_batch({"policy_id": "policy", "task_plan": [
            {"task_name": task, "seed": 0, "layout_id": 0} for task in tasks]})
        return self.service.start_batch(batch["batch_id"])

    def test_idle_memory_reclaim_requires_demand_then_fresh_cold_budget(self):
        snapshot = self.snapshot([False])
        pool = snapshot["resource_pools"][0]
        pool["memory_free_mib"] = 8153
        runtime = snapshot["metadata"]["runtime"]
        generation = "resident_" + "a" * 32
        runtime["scene_routing"]["node-gpu-0"]["generation"] = generation
        self.service.register_node(snapshot)
        beat = lambda: self.service.heartbeat("node", snapshot)
        self.assertNotIn("reclaim_idle_worker", beat())
        batch_id = self.start(0)["batch_id"]
        self.assertEqual(beat()["reclaim_idle_worker"], {
            "resource_pool_id": "node-gpu-0", "generation": generation, "reserve_mib": 8192,
        })
        runtime.update(scene_routing={}, warm_worker_pools=[])
        pool.update(memory_free_mib=20000, memory_stable=False)
        self.assertNotIn("reclaim_idle_worker", beat())
        state = lambda: self.service.get_batch(batch_id)["items"][0]["state"]
        self.assertEqual(state(), "queued")
        pool.update(memory_free_mib=10000, memory_stable=True)
        beat()
        self.assertEqual(state(), "queued")
        pool.update(memory_free_mib=12500)
        beat()
        self.assertEqual(state(), "assigned")

    def test_reclaim_skips_busy_gpu_and_satisfied_demand(self):
        snapshot = self.snapshot([True, False])
        runtime = snapshot["metadata"]["runtime"]
        for world in runtime["scene_routing"].values():
            world["generation"] = "resident_" + "a" * 32
        snapshot["resource_pools"][0]["memory_free_mib"] = 4000
        self.service.register_node(snapshot)
        self.start(1)
        self.assertNotIn("reclaim_idle_worker", self.service.heartbeat("node", snapshot))
        snapshot["resource_pools"][1]["memory_free_mib"] = 4000
        self.start(2)
        self.assertNotIn("reclaim_idle_worker", self.service.heartbeat("node", snapshot))

    def test_one_waiting_item_does_not_evict_every_idle_gpu(self):
        snapshot = self.snapshot([False, False])
        runtime = snapshot["metadata"]["runtime"]
        for i, pool in enumerate(snapshot["resource_pools"]):
            pool["memory_free_mib"] = 5000
            runtime["scene_routing"][pool["resource_pool_id"]]["generation"] = f"resident_{i:032x}"
        self.service.register_node(snapshot)
        batch = self.start(4)
        hint = self.service.heartbeat("node", snapshot)["reclaim_idle_worker"]
        self.assertEqual(hint["resource_pool_id"], "node-gpu-0")
        pool = snapshot["resource_pools"][0]
        pool.update(memory_stable=False, memory_free_mib=18000)
        runtime["warm_worker_pools"].remove("node-gpu-0")
        del runtime["scene_routing"]["node-gpu-0"]
        self.assertNotIn("reclaim_idle_worker", self.service.heartbeat("node", snapshot))
        pool.update(memory_stable=True)
        self.assertNotIn("reclaim_idle_worker", self.service.heartbeat("node", snapshot))
        self.assertEqual(self.service.get_batch(batch["batch_id"])["items"][0]["state"], "assigned")

    def test_interleaved_layouts_run_in_pairs_on_the_same_gpu(self):
        snapshot = self.snapshot([False, False])
        snapshot["metadata"]["runtime"].update(scene_routing={}, warm_worker_pools=[])
        self.service.register_node(snapshot)
        plan = [{"task_name": task, "seed": 1, "layout_id": layout}
                for layout in (0, 1) for task in ("stack_bowls", "stack_blocks")]
        batch = self.service.create_batch({"policy_id": "policy", "task_plan": plan})
        rows = self.service.start_batch(batch["batch_id"])["items"]
        self.assertEqual([x["resource_pool_id"] for x in rows],
                         ["node-gpu-0", "node-gpu-1", "node-gpu-0", "node-gpu-1"])

    def test_pair_prefers_room_for_both_over_one_hot_slot(self):
        self.service.register_node(self.snapshot([True, False]))
        rows = self.start(0, 7)["items"]
        self.assertEqual([x["resource_pool_id"] for x in rows], ["node-gpu-1"] * 2)

    def test_pair_skips_last_single_slot_then_backfills_it(self):
        snapshot = self.snapshot([False, False])
        snapshot["metadata"]["runtime"].update(scene_routing={}, warm_worker_pools=[])
        self.service.register_node(snapshot)
        plan = [{"task_name": task, "seed": 0, "layout_id": layout} for task, layout in (
            ("stack_blocks", 0), ("stack_bowls", 0), ("stack_bowls", 1), ("stack_blocks_random", 0),
        )]
        batch = self.service.create_batch({"policy_id": "policy", "task_plan": plan})
        rows = self.service.start_batch(batch["batch_id"])["items"]
        self.assertEqual([x["resource_pool_id"] for x in rows],
                         ["node-gpu-0", "node-gpu-1", "node-gpu-1", "node-gpu-0"])

    def test_large_task_spills_over_instead_of_waiting_for_one_gpu(self):
        self.service.register_node(self.snapshot([False, False]))
        rows = self.start(5, 6, 7)["items"]
        self.assertEqual([x["resource_pool_id"] for x in rows], ["node-gpu-0", "node-gpu-0", "node-gpu-1"])

    def test_cross_task_groups_prefer_nearby_simulation_limits(self):
        snapshot = self.snapshot([False, False])
        snapshot["metadata"]["runtime"].update(scene_routing={}, warm_worker_pools=[])
        self.service.register_node(snapshot)
        # The submitted order alternates short and long tasks. All four use
        # the same hardware and render interval.
        batch = self.start_tasks("deposit_coin", "pack_objects_into_box", "insert_key", "play_stacking_toy")
        self.assertEqual([x["resource_pool_id"] for x in batch["items"]],
                         ["node-gpu-0", "node-gpu-1", "node-gpu-0", "node-gpu-1"])

    def test_step_proximity_does_not_split_two_layouts_of_one_task(self):
        snapshot = self.snapshot([False, False])
        snapshot["metadata"]["runtime"].update(scene_routing={}, warm_worker_pools=[])
        self.service.register_node(snapshot)
        plan = [{"task_name": task, "seed": 0, "layout_id": layout} for task, layout in (
            ("deposit_coin", 0), ("insert_key", 0), ("deposit_coin", 1), ("insert_key", 1),
        )]
        batch = self.service.create_batch({"policy_id": "policy", "task_plan": plan})
        rows = self.service.start_batch(batch["batch_id"])["items"]
        self.assertEqual([x["resource_pool_id"] for x in rows],
                         ["node-gpu-0", "node-gpu-1", "node-gpu-0", "node-gpu-1"])

    def test_render_interval_splits_initial_wave_but_allows_compatible_tasks(self):
        snapshot = self.snapshot([False, False])
        # GPU 0 has room for all three. Capacity alone must not decide placement.
        self.service.workstation_pool(3)
        snapshot["workstations"].append({
            "resource_pool_id": "node-gpu-0", "workstation_id": "node-gpu-0-ws-03", "state": "idle",
        })
        snapshot["metadata"]["runtime"].update(scene_routing={}, warm_worker_pools=[])
        self.service.register_node(snapshot)
        batch = self.start_tasks("stack_bowls_random", "store_laptop_and_headphones", "deposit_coin")
        # The two compatible tasks fit the smaller card exactly.
        self.assertEqual([i["resource_pool_id"] for i in batch["items"]],
                         ["node-gpu-1", "node-gpu-0", "node-gpu-1"])
        sizes = {c["payload"]["task_name"]: c["payload"]["target_wave_size"]
                 for c in self.service.poll_commands("node", 0)}
        self.assertEqual(sizes, {"stack_bowls_random": 2, "deposit_coin": 2,
                                 "store_laptop_and_headphones": 1})

    def test_single_gpu_keeps_incompatible_item_queued_until_release(self):
        self.service.register_node(self.snapshot([False]))
        batch = self.start_tasks("deposit_coin", "store_laptop_and_headphones")
        waiting = batch["items"][1]
        self.assertEqual((waiting["state"], waiting["blocked_reason"]),
                         ("queued", "waiting_for_scene_drain"))
        self.assertIsNone(waiting["execution_id"])
        commands = self.service.poll_commands("node", 0)
        self.assertEqual(len(commands), 1)
        payload = commands[0]["payload"]
        self.assertEqual(payload["target_wave_size"], 1)
        for event, extra in [
            ("command_accepted", {"command_id": commands[0]["command_id"]}),
            ("execution_preparing", {}),
            ("execution_started", {"started_at": utc_now()}),
            ("execution_finished", {"result": {"success": True}}),
            ("execution_released", {"memory_free_mib": 24000, "observed_at": utc_now()}),
        ]:
            self.service.node_event("node", {**payload, "event_id": event, "event_type": event, **extra})
        resumed = self.service.get_batch(batch["batch_id"])["items"][1]
        self.assertEqual((resumed["state"], resumed["resource_pool_id"]), ("assigned", "node-gpu-0"))

    def test_different_robot_and_scene_use_separate_gpus(self):
        self.service.register_node(self.snapshot([False, False, False]))
        batch = self.start_tasks("deposit_coin", "imitate_sorting_sequence", "match_and_pick_from_conveyor")
        self.assertEqual([i["resource_pool_id"] for i in batch["items"]],
                         ["node-gpu-0", "node-gpu-1", "node-gpu-2"])

    def test_compatible_station_preferred_over_rebuilding_idle_gpu(self):
        self.service.register_node(self.snapshot([False, True]))
        item = self.start(1)["items"][0]
        self.assertEqual(item["workstation_id"], "node-gpu-1-ws-02")

    def test_incompatible_task_uses_idle_gpu_and_coalesces_cold_slots(self):
        self.service.register_node(self.snapshot([True, False]))
        items = self.start(7, 8)["items"]
        self.assertEqual([i["resource_pool_id"] for i in items], ["node-gpu-1", "node-gpu-1"])
        self.assertEqual([cmd["payload"]["target_wave_size"] for cmd in self.service.poll_commands("node", 0)], [2, 2])

    def test_drain_has_no_reservation_and_another_compatible_slot_keeps_working(self):
        self.service.register_node(self.snapshot([True, True]))
        batch = self.start(7, 1)
        waiting, hot = batch["items"]
        self.assertEqual((waiting["state"], waiting["blocked_reason"]), ("queued", "waiting_for_scene_drain"))
        self.assertIsNone(waiting["execution_id"])
        self.assertEqual(hot["workstation_id"], "node-gpu-1-ws-02")
        self.service.heartbeat("node", {"resource_pools": self.snapshot([False, True])["resource_pools"],
                                        "workstations": [{"workstation_id": "node-gpu-0-ws-01", "state": "idle"},
                                                         {"workstation_id": "node-gpu-0-ws-02", "state": "idle"},
                                                         {"workstation_id": "node-gpu-1-ws-01", "state": "running"},
                                                         {"workstation_id": "node-gpu-1-ws-02", "state": "reserved"}]})
        resumed = self.service.get_batch(batch["batch_id"])["items"][0]
        self.assertEqual((resumed["state"], resumed["resource_pool_id"]), ("assigned", "node-gpu-0"))


if __name__ == "__main__":
    unittest.main()
