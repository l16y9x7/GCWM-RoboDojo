import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from custom_benchmark.services.memory_guard import MemoryGuard


class MemoryGuardTests(unittest.TestCase):
    def setUp(self):
        self.cancel = threading.Event()
        self.guard = MemoryGuard([], shared=False)
        self.guard.reserve = 32
        self.guard.budget = 16
        self.guard.per_gpu = 2
        self.guard.limit = 3
        patcher = patch("custom_benchmark.services.memory_guard.available_mib", return_value=64)
        self.free = patcher.start()
        self.addCleanup(patcher.stop)

    def acquire(self, key, gpu='0'):
        name = gpu if self.guard.shared else key
        return self.guard.acquire(gpu, key, name, self.cancel)

    def assert_waits(self, fn, *args):
        self.cancel.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(fn, *args)
            try:
                time.sleep(0.04)
                self.assertFalse(waiting.done())
            finally:
                self.cancel.set()
            self.assertFalse(waiting.result(timeout=2))
        self.cancel.clear()

    def test_capacity_held_after_ready_until_exit(self):
        first = self.acquire('a')
        second = self.acquire('b')
        self.assertEqual(self.guard._pending(), 32)
        self.assert_waits(self.acquire, 'c', '1')
        for token in (first, second):
            self.assertTrue(token.recheck(self.cancel))
            token.ready()
        self.assertEqual(self.guard._pending(), 0)
        self.assert_waits(self.acquire, 'c')
        self.acquire('c', '1')
        self.assert_waits(self.acquire, 'd', '2')
        first.release()
        first.release()
        self.acquire('d')
        self.assertFalse(self.guard.waiting)

    def test_rechecks_before_launch_and_fails_closed(self):
        token = self.acquire('a')
        self.free.return_value = 47
        self.assert_waits(token.recheck, self.cancel)
        token.release()
        self.free.return_value = None
        self.assert_waits(self.acquire, 'b')

    def test_anonymous_growth_replaces_reservation_without_counting_cache(self):
        token = self.acquire('a')
        self.assertTrue(token.recheck(self.cancel))
        self.guard.containers['a'].update(anon_mib=9, current_mib=17)
        self.guard.sampled_at = time.monotonic()
        self.assertEqual(self.guard.snapshot()['pending_mib'], 7)
        self.guard.sampled_at -= 11
        self.assertEqual(self.guard._pending(), 16)

    def test_shared_growth_counted_once_above_warm_baseline(self):
        self.guard.shared = True
        first, second = self.acquire('a'), self.acquire('b')
        stats = self.guard.containers['0']
        stats.update(anon_mib=40)
        self.guard.sampled_at = time.monotonic()
        for token in (first, second):
            self.assertTrue(token.recheck(self.cancel))
        stats.update(anon_mib=50)
        self.assertEqual(self.guard._pending(), 22)
        first.ready()
        self.assertEqual(self.guard._pending(), 16)
        second.ready()
        first.release()
        second.release()
        self.assertEqual(self.guard.snapshot()['containers']['0']['anon_mib'], 50)

    def test_peak_survives_release_and_is_labelled_as_container_memory(self):
        token = self.acquire('a')
        sample = {'a': dict(pid='5', current_mib=11, peak_mib=15, anon_mib=10)}
        with patch('custom_benchmark.services.memory_guard._sample', return_value=sample):
            self.guard._refresh(('a',))
            self.free.return_value = 49
            sample['a'].update(current_mib=8, peak_mib=8)
            self.guard._refresh(('a',))
        token.release()
        with tempfile.TemporaryDirectory() as tmp:
            token.record(tmp)
            result = json.loads((Path(tmp) / 'memory.json').read_text())
        self.assertEqual(result['container_peak_mib'], 15)
        self.assertEqual(result['host_min_available_mib'], 49)
