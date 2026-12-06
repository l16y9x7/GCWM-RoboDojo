import io
import json
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock


class ScoreDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from env.reward_manager.reward_manager import RewardManager
        except ModuleNotFoundError as exc:
            if exc.name not in {"torch", "numpy", "shapely", "transforms3d", "scipy"}:
                raise
            raise unittest.SkipTest(f"simulator scoring dependency unavailable: {exc.name}") from exc
        cls.manager_class = RewardManager

    def manager(self):
        world = SimpleNamespace(take_action_cnt=[8, 17], station_items=[
            {"simulation_run_id": "other"}, {"simulation_run_id": "run-b", "layout_id": 9, "workstation_id": "ws-b"},
        ])
        env = SimpleNamespace(num_envs=1, slot=1, world=world, task_name="example", eval_seed=0,
                              success=[True], scene_manager=SimpleNamespace(layout_manager=Mock()),
                              robot_manager=Mock())
        rm = self.manager_class(1)
        rm.initialize(env)
        return rm

    def test_partial_scores_short_circuit_and_reuse(self):
        def run(enabled):
            rm = self.manager()
            if not enabled:
                rm.diagnostics = None
            passed = Mock(return_value=1)
            skipped = Mock(side_effect=AssertionError("short-circuited predicate ran"))
            blocked = Mock(return_value=0)
            rm.check([[passed, skipped], blocked])
            rm.score([[passed], [blocked]], [25, 100], score_mode="transition")
            log = io.StringIO()
            with redirect_stderr(log):
                for _ in range(2):
                    rm.step()
                    rm.get_reward(final_check=False)
                score = rm.get_score()[0]
                rm.log_final_score(0, False, score)
                rm.reset()
                rm.env.world.station_items[1] = {"simulation_run_id": "run-c", "layout_id": 10}
                rm.check([blocked])
                rm.step()
            return score, passed.call_count, blocked.call_count, [json.loads(line) for line in log.getvalue().splitlines()]

        score, passed, blocked, events = run(True)
        self.assertEqual((score, passed, blocked), run(False)[:3])
        self.assertEqual(score, 25)
        final = next(e for e in events if e["kind"] == "final")
        self.assertEqual((final["simulation_run_id"], final["layout_id"], final["slot"], final["sim_step"]),
                         ("run-b", 9, 1, 17))
        self.assertEqual(final["score"], 25)
        self.assertEqual(final["next_stage"]["all_of"][-1]["value"], 0)
        self.assertEqual(events[-1]["simulation_run_id"], "run-c")
        self.assertEqual(sum(e["kind"] == "progress" for e in events), 1)

    def test_spill_and_residual_use_the_graders_denominators(self):
        import numpy as np
        rm = self.manager()
        lm = rm.func_parser.layout_manager
        lm.get_instance_name.side_effect = lambda label, env_idx: label
        lm.get_instance_pose.side_effect = lambda inst_name, env_idx: (
            [2, 0, 0] if inst_name == "bottle" else [0, 0, 0], [1, 0, 0, 0])
        lm.get_instance_bbox_vertices.return_value = [[-.5, -.5, -.5], [.5, .5, .5]]
        read_particles = Mock(side_effect=[
            np.array([[0, 0, 0]] * 92 + [[4, 0, 0]] * 8),
            np.array([[0, 0, 0]] * 90 + [[2, 0, 0]] * 10),
        ])
        lm.get_scene_object.return_value = SimpleNamespace(get_particle_positions=read_particles)
        check = rm.is_A_fluid_in_B("wine", "cup", label_C="bottle", percentage_threshold=.97,
                                   C_residual_threshold=.15, max_spill_ratio=.03, ignore_scattered=False)
        log = io.StringIO()
        with redirect_stderr(log):
            self.assertFalse(rm.check_once(check, 0))
            self.assertTrue(rm.check_once(check, 0))
        spill, contained = [json.loads(line)["measured"] for line in log.getvalue().splitlines()]
        self.assertEqual((spill["reason"], spill["spill_fraction"]), ("spill_fraction_above_limit", .08))
        self.assertEqual((contained["bottle_fraction"], contained["cup_fraction_of_poured"]), (.1, 1))
        self.assertEqual(read_particles.call_count, 2)
        self.assertNotIn("_score_metrics", check[1])

        negative = rm.is_A_fluid_not_in_B("wine", "cup", label_C="bottle")
        read_particles.side_effect = [np.array([[2, 0, 0]]), np.array([[0, 0, 0]])]
        log = io.StringIO()
        with redirect_stderr(log):
            self.assertTrue(rm.check_once(negative, 0))
            self.assertFalse(rm.check_once(negative, 0))
        empty, full = [json.loads(line)["measured"] for line in log.getvalue().splitlines()]
        self.assertNotIn("reason", empty)
        self.assertEqual(empty["fluid_in_target_check_reason"], "no_particles_poured")
        self.assertEqual(full["reason"], "fluid_in_target")

    def test_xylophone_logs_the_speed_and_force_of_the_same_impact(self):
        import numpy as np
        rm = self.manager()
        fp = rm.func_parser
        fp._functional_point_center = lambda idx, label, *args: np.array([0., 0., .02 if label == "mallet" else 0.])
        fp._point_in_body_frame = lambda *args: np.zeros(3)
        def sample(step, speed, force):
            state = {"pos": [0, 0, .02], "quat": [1, 0, 0, 0], "com_local": [0, 0, 0],
                     "ang": [0, 0, 0], "lin": [0, 0, -speed]}
            return {"step": step, "states": {"mallet": state}, "positions": [[0, 0, 0]], "forces": [force],
                    "prev_positions": [], "prev_forces": []}
        samples = Mock(side_effect=[[sample(1, .6, .8), sample(2, .1, 3)], [sample(3, .4, 4)]])
        rm.env.contact_monitor = SimpleNamespace(ready=True, current_step=2, epoch=1, get_contact_samples=samples)
        check = rm.is_A_contact_force_above_threshold("mallet", "xylophone", force_threshold=2.,
                    A_functional_tag="beat", B_functional_tag="hit_0", min_downward_speed=.3,
                    require_contact_onset=True, onset_prev_force_threshold=.5, z_lower=.01, z_upper=.036)
        log = io.StringIO()
        with redirect_stderr(log):
            self.assertFalse(rm.check_once(check, 0))
            rm.env.contact_monitor.current_step = 3
            self.assertTrue(rm.check_once(check, 0))
        slow, hit = [json.loads(line)["measured"] for line in log.getvalue().splitlines()]
        self.assertEqual((slow["physics_step"], slow["downward_speed_m_s"], slow["target_contact_force_n"]),
                         (2, .1, 3))
        self.assertEqual(slow["reason"], "downward_speed_below_threshold")
        self.assertEqual((hit["physics_step"], hit["reason"]), (3, "strike_matched"))
        self.assertEqual(samples.call_count, 2)

    def test_log_sink_failure_does_not_change_a_verdict(self):
        rm = self.manager()
        sink = Mock()
        sink.write.side_effect = BrokenPipeError()
        predicate = Mock(return_value=1)
        with redirect_stderr(sink):
            self.assertTrue(rm.check_once(predicate, 0))
            rm.log_final_score(0, True, 100)
        predicate.assert_called_once_with(0)

    def test_recreated_checks_do_not_flood_the_shared_wave_log(self):
        rm = self.manager_class(2)
        env = SimpleNamespace(num_envs=2, take_action_cnt=[1, 1], task_name="example", eval_seed=0,
                              env_seeds=[8, 9], score_wave_items=[{"simulation_run_id": "a"}, {"simulation_run_id": "b"}],
                              scene_manager=SimpleNamespace(layout_manager=Mock()), robot_manager=Mock())
        rm.initialize(env)
        rm.func_parser.is_axis_up = Mock(return_value=0.0)
        log = io.StringIO()
        with redirect_stderr(log):
            for step in range(1, 11):
                env.take_action_cnt[:] = [step, step]
                for idx in (0, 1):
                    rm.check_once(rm.is_axis_up("bottle", [0, 0, 1], threshold=30), idx)
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([(e["simulation_run_id"], e["layout_id"]) for e in rows], [("a", 8), ("b", 9)])
        self.assertEqual(rm.func_parser.is_axis_up.call_count, 20)
