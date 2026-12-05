from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from sim_execution.station_worker import StationTicket, StationWorkers
from src.eval_client.resident import WorkerInbox, read_json, write_json
from src.eval_client.scene_reuse import layout_key, reset_layout, resident_layout_key


class ResidentStationTests(unittest.TestCase):
    def test_pose_reset_preserves_native_handles_and_leaves_peer_alone(self):
        original = {"Table": {"default": "wood", "scale": [1, 1, 0.1], "default_pos": [0, 0, 1]},
                    "Rigid": {"bowl": [{"category_idx": n, "label": str(n), "default_pos": [0, 0, 1],
                                        "physics": {"type": "rigid", "mass": 0.2}} for n in [3, 4]]}}
        target = deepcopy(original)
        target["Rigid"]["bowl"].reverse()
        target["Rigid"]["bowl"][0].update(label="destination", default_pos=[1, 0, 2])
        target["Table"]["default_pos"][2] = 2
        self.assertEqual(layout_key(target), layout_key(original))
        different = deepcopy(original)
        different["Rigid"]["bowl"][0]["physics"]["mass"] = 1
        self.assertNotEqual(layout_key(different), layout_key(original))
        self.assertIsNone(layout_key({**original, "Articulation": {"door": [{}]}}))

        live = deepcopy(original)
        for row in live["Rigid"]["bowl"]:
            row["inst_name"] = "prim" + row["label"]
        handles = {name: Mock() for name in ["prim3", "prim4"]}
        peer, table = Mock(), Mock(is_static=True, scale=[1, 1, 0.1])
        records = {kind: SimpleNamespace(layout_records_by_env=[[], ["peer"]]) for kind in ("Rigid", "Geometry")}
        records["Rigid"].layout_records_by_env[0] = deepcopy(live["Rigid"]["bowl"])
        lm = Mock(saved_layouts=[original, None], table_info=[{}, {}], layout_valid=[False, True],
                  object_records_by_type=records)
        lm.set_saved_layout.side_effect = lambda i, value: lm.saved_layouts.__setitem__(i, value)
        manager = SimpleNamespace(config={"env0": live}, _tables=[table, None], layout_manager=lm,
                                  _rigid_and_dynamic_objects=[handles, {"other": peer}], _geometry_objects=[{}, {}])
        self.assertEqual(resident_layout_key(manager, 0), layout_key(original))
        restore = reset_layout(manager, 0, target)
        restore()
        self.assertEqual([r["inst_name"] for r in records["Rigid"].layout_records_by_env[0]], ["prim4", "prim3"])
        self.assertEqual(live["Rigid"]["bowl"][0]["label"], "destination")
        handles["prim4"].set_local_pose.assert_called_with(translation=[1, 0, 2], orientation=(1, 0, 0, 0))
        self.assertEqual(handles["prim4"]._apply_default_velocities.call_count, 2)
        table.set_local_scale.assert_not_called()
        self.assertEqual(lm.table_info[0]["height"], 2.05)
        self.assertEqual(peer.mock_calls, [])
        self.assertEqual(records["Rigid"].layout_records_by_env[1], ["peer"])
        with TemporaryDirectory() as tmp:
            inbox = WorkerInbox(Path(tmp) / "_runtime/workers/2/gen", {"common": {"robot_config": "dual_x5"},
                                "tasks": {"classify_objects": {"data_source": "teleop"}}})
            item = dict(task_name="stack_bowls", simulation_run_id="a", capacity=2, seed=0, layout_id=0, slot_index=0)
            changed_physics = {**item, "task_name": "classify_objects", "simulation_run_id": "b"}
            inbox.world_ready(SimpleNamespace(station_items=[item, None], end_flag=[False, True], scene_manager=manager))
            inbox.pending = [changed_physics]
            self.assertEqual(list(inbox.compatible(item)), [changed_physics])
            self.assertEqual(inbox.replacements(item, {0}, lambda **kwargs: target), [])
            self.assertEqual(inbox.scene_state["phase"], "draining")
        del handles["prim3"]
        self.assertIsNone(resident_layout_key(manager, 0))

    def test_worker_rechecks_actual_layout_and_recovers_after_cancelled_drain(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = WorkerInbox(root / "_runtime/workers/2/gen", {})
            first = dict(simulation_run_id="first", task_name="stack_bowls", seed=0, layout_id=0,
                         capacity=2, slot_index=0, queued_at="2020-01-01T00:00:00Z")
            same, other = {"Rigid": {"bowl": [{"category_idx": 1}]}}, {"Rigid": {"cup": [{"category_idx": 3}]}}
            key = layout_key(same)
            inbox.publish_scenes("ready", slots=[{"key": key, "layout": "stack_bowls:0:0",
                                                   "default_matches": True, "exceptions": ["different_robot"]}, None])
            alias = {**first, "simulation_run_id": "alias", "layout_id": 1}
            swap = {**first, "simulation_run_id": "swap", "layout_id": 2, "slot_index": 1}
            # Both requests predate this world, so rebuilding must not wait on a
            # collection timeout for commands which have already finished.
            swap.update(target_wave_size=2, collect_timeout_s=120)
            for item in (alias, swap):
                write_json(inbox.pending_dir / (item["simulation_run_id"] + ".json"), item)
            inbox.refresh()
            load = lambda *, item: same if item["layout_id"] == 1 else other
            self.assertEqual(inbox.replacements(first, {0, 1}, load), [(alias, same)])
            inbox.take(alias)
            self.assertEqual(read_json(inbox.root / "scenes.json")["phase"], "draining")
            self.assertTrue((inbox.pending_dir / "swap.json").exists())
            self.assertEqual(inbox.replacements(first, {0, 1}, load), [])
            self.assertEqual(inbox.initial_group(), [swap])
            write_json(inbox.runtime / "cancel/swap.json", {})
            inbox.next_poll = 0
            inbox.refresh()
            self.assertEqual(inbox.replacements(first, {0, 1}, load), [])
            self.assertEqual(inbox.scene_state["phase"], "ready")
            # The host indexes equivalent layouts by content and hardware, even across task names.
            assets = root / "assets"
            directory = assets / "Eval_Layout/RoboDojo/arx_x5/0"
            for name, value in [("stack_bowls_1", same), ("stack_blocks_2", other), ("different_robot_0", same)]:
                write_json(directory / (name + ".json"), value)
            settings = SimpleNamespace(asset_mount_path=assets, env_cfg="arx_x5", node_id="n",
                                       workstation_id=lambda gpu, i: f"n-gpu-{gpu}-ws-{i:02d}")
            host = StationWorkers(SimpleNamespace(settings=settings))
            host.workers["2"] = (Mock(poll=lambda: None), inbox.root)
            host.index_started = True
            host._index_layouts()
            status = host.scene_routing()["n-gpu-2"]
            route = status["slots"]["n-gpu-2-ws-01"]
            self.assertEqual(status["layouts"][route], ["stack_bowls:0:0", "stack_bowls:0:1"])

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
                                  take_action_cnt=[283, 91], step_limit_for=lambda slot: [800, 300][slot],
                                  runtime_incomplete_episodes={}, unstable_envs=set(), video_writers={0: {"head": object()}},
                                  save_video_writers=Mock())
            worker = Mock(pid=123)
            worker.poll.return_value = None
            ticket = StationTicket(worker, inbox.root, "a")
            inbox.marker(first, "episode_started", step_limit=800)
            finish_video = inbox.complete(env, 0)
            terminal = lambda run: read_json(inbox.runtime / (run + ".json"))
            self.assertEqual(ticket.wait_result(terminal), 0)
            self.assertTrue(terminal("a")["success"])
            self.assertEqual(terminal("a")["step_limit"], 800)
            detail = read_json(inbox.report_dir(first) / "_result.json")["details"]["0"]
            self.assertEqual((detail["sim_step"], detail["step_limit"]), (283, 800))
            self.assertIsNone(terminal("b"))
            self.assertIsNone(ticket.poll())
            env.save_video_writers.assert_not_called()
            finish_video()
            inbox.released(first)
            self.assertEqual(ticket.poll(), 0)
