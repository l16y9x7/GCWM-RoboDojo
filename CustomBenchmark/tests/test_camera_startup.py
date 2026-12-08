"""Exercise the render-only camera fence without importing Isaac or using a GPU."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, PROJECT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sync = load("_camera_test_sync", "runtime/env/camera_manager/capture/render_sync.py")
desc_module = ModuleType("env.description_manager.desc_manager")
desc_module.DescManager = Mock()
with patch.dict(sys.modules, {desc_module.__name__: desc_module}):
    obs_module = load("_camera_test_obs", "runtime/env/observation_manager/obs_manager.py")


class RenderEnv:
    def __init__(self, step_s=0.1):
        self.renders = 0
        self.wall_s = 0.0
        self.step_s = step_s
        self.physics_time = 3.0
        self.sim_step = Mock(side_effect=AssertionError("must not step physics"))

    def render(self):
        self.renders += 1
        self.wall_s += self.step_s

    def sleep(self, seconds):
        self.wall_s += seconds


@contextlib.contextmanager
def runtime(env, clock):
    fake_time = SimpleNamespace(monotonic=lambda: env.wall_s, sleep=env.sleep)
    stream = io.StringIO()
    with patch.object(sync, "time", fake_time), \
         patch.object(sync, "dispatcher_time", clock), \
         patch.object(sync, "zero_delay_active", return_value=True), \
         patch.dict(sys.modules, {"env.camera_manager.capture.render_sync": sync}), \
         contextlib.redirect_stdout(stream):
        yield stream


class CameraFenceTests(unittest.TestCase):
    def test_cold_start_can_exceed_render_cap_but_needs_fresh_delivery(self):
        env = RenderEnv()
        ready = Mock(return_value=True)
        # Clock appears after the old 24-render deadline. Its first value is
        # merely a baseline; only the next update proves a frame was delivered.
        with runtime(env, lambda: None if env.renders < 30 else env.renders):
            count = sync.wait_for_latest_cameras(
                env, max_passes=24, startup_timeout_s=10, frame_ready=ready)
        self.assertEqual(count, 31)
        ready.assert_called_once()
        self.assertEqual(env.physics_time, 3.0)
        env.sim_step.assert_not_called()

    def test_regular_capture_rejects_missing_or_stalled_clock(self):
        for stamp in (None, 1.0):
            with self.subTest(stamp=stamp):
                env = RenderEnv()
                with runtime(env, lambda: stamp), self.assertRaises(TimeoutError):
                    sync.wait_for_latest_cameras(env, max_passes=4)
                self.assertEqual(env.renders, 4)

    def test_missing_clock_cannot_promote_readable_buffers_to_fresh(self):
        env = RenderEnv(step_s=1)
        ready = Mock(return_value=True)
        diagnostics = Mock(return_value={"ready": True})
        with runtime(env, lambda: None) as output, self.assertRaises(TimeoutError) as error:
            sync.wait_for_latest_cameras(env, startup_timeout_s=3,
                frame_ready=ready, diagnostics=diagnostics)
        ready.assert_not_called()
        self.assertLessEqual(env.renders, 3)
        self.assertIn('"clock": "missing"', str(error.exception))
        self.assertIn('"ready": true', output.getvalue())

    def test_stalled_clock_stops_at_wall_budget_even_with_valid_buffer(self):
        env = RenderEnv(step_s=0.5)
        ready = Mock(return_value=True)
        with runtime(env, lambda: 42.0), self.assertRaises(TimeoutError) as error:
            sync.wait_for_latest_cameras(env, startup_timeout_s=2, frame_ready=ready)
        self.assertIn('"clock": "stalled"', str(error.exception))
        ready.assert_not_called()
        self.assertEqual(env.physics_time, 3.0)

    def test_normal_capture_counts_only_actual_clock_changes(self):
        env = RenderEnv()
        with runtime(env, lambda: env.renders // 2):
            count = sync.wait_for_latest_cameras(env, min_passes=2, max_passes=8)
        self.assertEqual(count, 4)

    def test_pre_render_diagnostic_error_does_not_abort_startup(self):
        env = RenderEnv()
        diagnostics = Mock(side_effect=RuntimeError("not initialized yet"))
        with runtime(env, lambda: env.renders):
            count = sync.wait_for_latest_cameras(env, startup_timeout_s=3,
                frame_ready=lambda: True, diagnostics=diagnostics)
        self.assertEqual(count, 1)

    def test_invalid_startup_budget_is_rejected_without_rendering(self):
        for budget in (0, -1, float("inf"), float("nan")):
            env = RenderEnv()
            with runtime(env, lambda: 0), self.assertRaises(ValueError):
                sync.wait_for_latest_cameras(env, startup_timeout_s=budget)
            self.assertEqual(env.renders, 0)


class CameraWarmupTests(unittest.TestCase):
    def manager(self, env, image_for):
        manager = obs_module.ObsManager.__new__(obs_module.ObsManager)
        manager.env = env
        manager.capture_render_passes = 1
        manager.capture_render_max_passes = 16
        manager.camera_startup_timeout_s = 10
        manager.capture_manager = SimpleNamespace(
            num_cams=3, annotator_type=[["rgb"] for _ in range(3)],
            tiled_cameras=[SimpleNamespace(camera_resolution=(8, 6)) for _ in range(3)],
            step=lambda **kw: [{"rgb": [{"data": image_for(camera)}]} for camera in range(3)])
        return manager

    def rgb(self, value=(120, 90, 60)):
        return np.full((6, 8, 3), value, dtype=np.uint8)

    def test_all_three_views_must_fill_then_have_three_stable_fresh_deliveries(self):
        env = RenderEnv()
        # Head/left are ready early, but the right camera has no image until #31.
        manager = self.manager(env, lambda camera: self.rgb(
            (0, 0, 0) if camera == 2 and env.renders < 31 else (120, 90, 60)))
        with runtime(env, lambda: env.renders):
            count = manager.warmup_cameras([0])
        self.assertEqual(count, 33)
        self.assertEqual(env.physics_time, 3.0)
        env.sim_step.assert_not_called()

    def test_exposure_change_resets_the_stable_window(self):
        env = RenderEnv()
        manager = self.manager(env, lambda camera: self.rgb(
            (80, 50, 20) if env.renders < 3 else (150, 100, 70)))
        with runtime(env, lambda: env.renders):
            count = manager.warmup_cameras([0])
        self.assertEqual(count, 5)

    def test_dim_gray_views_need_eight_fresh_stable_deliveries(self):
        env = RenderEnv()
        manager = self.manager(env, lambda camera: self.rgb((15, 15, 15)))
        with runtime(env, lambda: env.renders):
            count = manager.warmup_cameras([0])
        self.assertEqual(count, 8)

    def test_diagnostic_reads_do_not_count_toward_exposure_stability(self):
        env = RenderEnv(step_s=1)
        manager = self.manager(env, lambda camera: self.rgb())
        manager.camera_startup_timeout_s = 6
        with runtime(env, lambda: None), self.assertRaises(TimeoutError) as error:
            manager.warmup_cameras([0])
        self.assertIn('"ready": true', str(error.exception))
        self.assertIn('"valid_deliveries": 0', str(error.exception))
        self.assertIn('"stable_deliveries": 0', str(error.exception))


if __name__ == "__main__":
    unittest.main()
