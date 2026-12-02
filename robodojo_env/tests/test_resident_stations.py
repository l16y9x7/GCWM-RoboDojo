from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from sim_execution.station_worker import StationTicket
from src.eval_client.resident import WorkerInbox, read_json, write_json


class ResidentStationTests(unittest.TestCase):
    def test_pending_hardware_change_drains_the_current_profile_in_fifo_order(self):
        with TemporaryDirectory() as tmp:
            inbox = WorkerInbox(Path(tmp) / "_runtime/workers/2/gen", {
                "common": {"robot_config": "dual_x5"},
                "tasks": {"imitate_sorting_sequence": {"robot_config": "dual_x5_and_franka_competition"}},
            })
            names = ["stack_bowls", "stack_blocks", "imitate_sorting_sequence", "stack_bowls"]
            for index, name in enumerate(names):
                run = str(index)
                write_json(inbox.pending_dir / (run + ".json"), {
                    "simulation_run_id": run, "task_name": name, "capacity": 2, "queued_at": run,
                })
            inbox.refresh()
            self.assertEqual([i["task_name"] for i in inbox.compatible(inbox.pending[0])], names[:2])
            inbox.take(inbox.pending[0])
            inbox.take(inbox.pending[0])
            self.assertEqual([i["task_name"] for i in inbox.compatible(inbox.pending[0])], names[2:3])

    def test_grade_is_readable_before_video_release_and_before_the_other_slot_finishes(self):
        with TemporaryDirectory() as tmp:
            inbox = WorkerInbox(Path(tmp) / "_runtime/workers/2/gen", {})
            first = dict(simulation_run_id="a", task_name="stack_bowls", layout_id=7,
                         seed=0, env_cfg="arx_x5", policy_name="test")
            other = {**first, "simulation_run_id": "b"}
            env = SimpleNamespace(station_items=[first, other], station_tasks=[None, None], success=[True, False],
                                  runtime_incomplete_episodes={}, unstable_envs=set(), video_writers={0: {"head": object()}},
                                  save_video_writers=Mock())
            worker = Mock(pid=123)
            worker.poll.return_value = None
            ticket = StationTicket(worker, inbox.root, "a")
            inbox.marker(first, "episode_started")
            finish_video = inbox.complete(env, 0)
            terminal = lambda run: read_json(inbox.runtime / (run + ".json"))
            self.assertEqual(ticket.wait_result(terminal), 0)
            self.assertTrue(terminal("a")["success"])
            self.assertIsNone(terminal("b"))
            self.assertIsNone(ticket.poll())
            env.save_video_writers.assert_not_called()
            finish_video()
            inbox.released(first)
            self.assertEqual(ticket.poll(), 0)
