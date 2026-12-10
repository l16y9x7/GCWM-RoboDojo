"""Concurrent cold starts, early release, cancellation, and host watchdogs."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from custom_benchmark.services.startup_gate import StartupGate
from custom_benchmark.services.docker_backend import DockerBackend
from custom_benchmark.services.runtime import RuntimeConfig


class StartupGateTests(unittest.TestCase):
    def test_ten_submissions_bound_cold_start_but_allow_ten_ready_workers(self):
        gate = StartupGate(2, 1)
        barrier = threading.Barrier(10)
        lock = threading.Lock()
        active, peak = {}, [0]
        def work(index):
            gpu = str(index % 4)
            lease = gate.acquire(gpu, threading.Event())
            with lock:
                active[gpu] = active.get(gpu, 0) + 1
                self.assertEqual(active[gpu], 1)
                peak[0] = max(peak[0], sum(active.values()))
            time.sleep(0.01)
            with lock:
                active[gpu] -= 1
            lease.release()  # scene_ready, while the worker remains alive
            lease.release()  # duplicate events cannot release twice
            barrier.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(work, range(10)))
        self.assertEqual(peak[0], 2)
        self.assertEqual(sum(gate.active.values()), 0)

    def test_cancelled_waiter_never_acquires_or_leaks_a_slot(self):
        gate = StartupGate(1, 1)
        lease = gate.acquire('0', threading.Event())
        cancel = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(gate.acquire, '0', cancel)
            cancel.set()
            self.assertIsNone(waiting.result(timeout=2))
        lease.release()
        self.assertFalse(gate.waiters)
        self.assertEqual(sum(gate.active.values()), 0)

    def test_busy_gpu_does_not_block_other_gpu(self):
        gate = StartupGate(2, 1)
        held = gate.acquire('0', threading.Event())
        cancel = threading.Event()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(gate.acquire, '0', cancel)
            second = pool.submit(gate.acquire, '1', threading.Event())
            other = second.result(timeout=2)
            self.assertFalse(first.done())
            other.release()
            cancel.set()
            self.assertIsNone(first.result(timeout=2))
        held.release()


class StartupWatchdogTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.backend = DockerBackend(RuntimeConfig('node', '0', root / 'state', root / 'results'))
        self.backend.memory_guard = Mock()
        self.backend.material_cache = root / 'materials'
        self.backend.material_cache.mkdir()
        self.run_dir = root / 'run'
        self.run_dir.mkdir()
        self.payload = dict(execution_id='exec-one', simulation_run_id='sim-one', node_id='node',
                            resource_pool_id='node-gpu-0', workstation_id='node-gpu-0-ws-01',
                            benchmark_id='custom10', benchmark_version='0.1.0',
                            task_name='arrange_tableware_relations', policy_session_id='session-one')

    def test_blocked_native_worker_is_stopped_before_startup_permit_is_reused(self):
        clock = [0.0]
        process = Mock(returncode=None)
        def poll():
            clock[0] = 901
            return process.returncode
        process.poll.side_effect = poll
        def stop(payload):
            self.assertEqual(sum(self.backend.startup_gate.active.values()), 1)
            process.returncode = 137
            return True
        with patch('custom_benchmark.services.docker_backend.time.monotonic', side_effect=lambda: clock[0]), \
             patch('custom_benchmark.services.docker_backend.subprocess.Popen', return_value=process), \
             patch.object(self.backend, 'stop', side_effect=stop) as stopped:
            with self.assertRaisesRegex(TimeoutError, 'startup exceeded 900s'):
                self.backend._run_session(self.run_dir, self.payload, lambda *a: None, threading.Event())
        stopped.assert_called_once_with(self.payload)
        process.wait.assert_called_once_with(timeout=30)
        self.assertEqual(sum(self.backend.startup_gate.active.values()), 0)

    def test_failed_cleanup_quarantines_startup_slot(self):
        process = Mock(returncode=None)
        process.poll.return_value = None
        cancel = threading.Event()
        def launch(*args, **kwargs):
            cancel.set()
            return process
        with patch('custom_benchmark.services.docker_backend.subprocess.Popen', side_effect=launch), \
             patch.object(self.backend, 'stop', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'cleanup unconfirmed'):
                self.backend._run_session(self.run_dir, self.payload, lambda *a: None, cancel)
        self.assertEqual(sum(self.backend.startup_gate.active.values()), 1)
        self.assertEqual(json.loads((self.run_dir / 'startup.json').read_text())['state'], 'cleanup_unconfirmed')

    def test_launch_failure_releases_slot(self):
        with patch('custom_benchmark.services.docker_backend.subprocess.Popen', side_effect=OSError('launch failed')):
            with self.assertRaisesRegex(OSError, 'launch failed'):
                self.backend._run_session(self.run_dir, self.payload, lambda *a: None, threading.Event())
        self.assertEqual(sum(self.backend.startup_gate.active.values()), 0)

    def test_ready_event_ends_startup_deadline_but_retains_total_deadline(self):
        clock = [0.0]
        process = Mock(returncode=None)
        calls = [0]
        def poll():
            calls[0] += 1
            clock[0] = 901
            if calls[0] > 1:
                process.returncode = 0
            return process.returncode
        process.poll.side_effect = poll
        def launch(*a, **kw):
            (self.run_dir / 'lifecycle.jsonl').write_text('{"event":"scene_ready"}\n')
            (self.run_dir / 'result.json').write_text('{"status":"failed","success":false}')
            return process
        def event(*a):
            self.assertEqual(sum(self.backend.startup_gate.active.values()), 0)
        with patch('custom_benchmark.services.docker_backend.time.monotonic', side_effect=lambda: clock[0]), \
             patch('custom_benchmark.services.docker_backend.subprocess.Popen', side_effect=launch), \
             patch.object(self.backend, 'publish_result'), patch.object(self.backend, 'stop') as stop:
            result = self.backend._run_session(self.run_dir, self.payload, event, threading.Event())
        self.assertEqual(result['status'], 'failed')
        stop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
