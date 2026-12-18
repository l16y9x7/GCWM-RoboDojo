"""Host RAM admission for custom workers. All local launches share this guard."""
from collections import Counter
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time


def available_mib():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) // 1024
    except (OSError, IndexError, ValueError):
        pass
    return None


def _limit(key, default, minimum=1):
    value = int(os.environ.get('CUSTOM_BENCHMARK_' + key, default))
    if value < minimum:
        raise ValueError(f'{key} must be >= {minimum}')
    return value


def _usage(pid):
    # cgroup memory includes file cache. Only credit anonymous memory against
    # startup reservations, since MemAvailable can already include cached files.
    for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines():
        hierarchy, controllers, path = line.split(':', 2)
        if hierarchy == '0':
            root = Path('/sys/fs/cgroup')
            current, peak, anon = 'memory.current', 'memory.peak', 'anon'
        elif 'memory' in controllers.split(','):
            root = Path('/sys/fs/cgroup/memory')
            current, peak, anon = 'memory.usage_in_bytes', 'memory.max_usage_in_bytes', 'total_rss'
        else:
            continue
        group = (root / path.lstrip('/')).resolve()
        if group == root or not group.is_relative_to(root) or not (group / current).is_file():
            continue
        mib = 1024 ** 2
        used = int((group / current).read_text()) // mib
        peak_used = int((group / peak).read_text()) // mib if (group / peak).exists() else used
        stats = dict(row.split() for row in (group / 'memory.stat').read_text().splitlines())
        return dict(current_mib=used, peak_mib=max(peak_used, used), anon_mib=int(stats.get(anon, 0)) // mib)
    return {}


def _sample(docker, names):
    # One bounded call on a background thread. Never delay a status heartbeat
    # or admission check while Docker is blocked under memory pressure.
    result = subprocess.run([*docker, 'inspect', '--type', 'container', '-f',
                             '{{.Name}} {{.State.Pid}}', *names], capture_output=True,
                            text=True, timeout=3, check=False)
    rows = {}
    for line in result.stdout.splitlines():
        name, pid = line.split()
        if name.lstrip('/') in names and pid.isdigit() and int(pid) > 0:
            try:
                rows[name.lstrip('/')] = {**_usage(pid), 'pid': pid}
            except (OSError, ValueError):
                rows[name.lstrip('/')] = {}
    return rows


class Reservation:
    def __init__(self, guard, gpu, execution_id, name):
        self.guard, self.gpu, self.execution_id, self.name = guard, gpu, execution_id, name
        self.phase = 'reserved'
        self.peak_mib = self.minimum_available_mib = None
        self.quarantined = False
        self.ephemeral = not guard.shared

    def record(self, run_dir):
        """Persist observed container usage, never attribute shared RAM to one slot."""
        try:
            with self.guard.condition:
                data = dict(execution_id=self.execution_id, container=self.name,
                            shared=not self.ephemeral, container_peak_mib=self.peak_mib,
                            host_min_available_mib=self.minimum_available_mib)
            (Path(run_dir) / 'memory.json').write_text(json.dumps(data), encoding='utf-8')
        except OSError:
            logging.getLogger(__name__).warning('Could not write memory sample for %s', self.execution_id,
                                                exc_info=True)

    def recheck(self, cancel):
        # Other requests may be waiting behind this one for a cold-start
        # permit. Only already launching requests take precedence here.
        g = self.guard
        with g.condition:
            while not cancel.is_set():
                if self.phase != 'reserved':
                    raise RuntimeError('RAM reservation already used')
                if g._room(launching_only=True):
                    self.phase = 'starting'
                    if self.name not in g.baselines:
                        g.baselines[self.name] = g._anon(self.name) if g.shared else 0
                    return True
                g.condition.wait(0.5)
            return False

    def ready(self):
        with self.guard.condition:
            self.phase = 'ready'
            self.guard._reset_baseline(self.name)

    def release(self):
        with self.guard.condition:
            if self.guard.active.get(self.execution_id) is not self:
                return
            del self.guard.active[self.execution_id]
            self.guard._reset_baseline(self.name)
            if self.ephemeral:
                self.guard.containers.pop(self.name, None)


class MemoryGuard:
    def __init__(self, docker, *, shared):
        self.docker, self.shared = docker, shared
        self.reserve = _limit('RAM_RESERVE_MIB', 32768, 0)
        self.budget = _limit('RAM_PER_WORKER_MIB', 16384)
        self.per_gpu = _limit('MAX_ACTIVE_PER_GPU', 2)
        self.limit = _limit('MAX_ACTIVE', 8)
        self.condition = threading.Condition()
        self.active, self.waiting, self.containers, self.baselines = {}, {}, {}, {}
        self.sampling = False
        self.sampled_at = 0

    def _anon(self, name):
        if time.monotonic() - self.sampled_at > 10:
            return None
        return self.containers.get(name, {}).get('anon_mib')

    def _reset_baseline(self, name):
        # Shared cgroups cannot attribute growth to individual stations. Once
        # one finishes startup, credit only subsequent growth to its siblings.
        if any(t.name == name and t.phase == 'starting' for t in self.active.values()):
            self.baselines[name] = self._anon(name)
        else:
            self.baselines.pop(name, None)
        self.condition.notify_all()

    def _pending(self, launching_only=False):
        starting = Counter(t.name for t in self.active.values() if t.phase == 'starting')
        pending = 0 if launching_only else self.budget * sum(t.phase == 'reserved' for t in self.active.values())
        for name, count in starting.items():
            # Credit growth only once per container. Without a trustworthy
            # baseline keep the full allowance until ready.
            current, base = self._anon(name), self.baselines[name]
            credit = max(0, current - base) if current is not None and base is not None else 0
            pending += max(0, count * self.budget - credit)
        return pending

    def _room(self, launching_only=False):
        free = available_mib()
        return free is not None and free >= self.reserve + self._pending(launching_only) + self.budget

    def acquire(self, gpu, execution_id, name, cancel):
        gpu = str(gpu)
        with self.condition:
            if execution_id in self.waiting or execution_id in self.active:
                raise ValueError('duplicate RAM reservation')
            self.waiting[execution_id] = gpu
            try:
                while not cancel.is_set():
                    counts = Counter(t.gpu for t in self.active.values())
                    first = next((k for k, g in self.waiting.items() if counts[g] < self.per_gpu), None)
                    if first == execution_id and len(self.active) < self.limit and self._room():
                        token = Reservation(self, gpu, execution_id, name)
                        self.active[execution_id] = token
                        self.containers.setdefault(name, {'gpu_index': gpu})
                        return token
                    self.condition.wait(0.5)
                return None
            finally:
                self.waiting.pop(execution_id, None)
                self.condition.notify_all()

    def _refresh(self, names):
        try:
            rows = _sample(self.docker, names)
        except (OSError, ValueError, subprocess.SubprocessError):
            rows = {}
        with self.condition:
            for name in names:
                if name not in self.containers:
                    continue
                old = self.containers[name]
                current = rows.get(name, {})
                self.containers[name] = {'gpu_index': old['gpu_index'], **current}
                if current.get('peak_mib') is not None and current.get('pid') == old.get('pid'):
                    self.containers[name]['peak_mib'] = max(old.get('peak_mib', 0), current['peak_mib'])
            free = available_mib()
            for token in self.active.values():
                peak = self.containers[token.name].get('peak_mib')
                if peak is not None:
                    token.peak_mib = max(token.peak_mib or 0, peak)
                if free is not None and (token.minimum_available_mib is None or free < token.minimum_available_mib):
                    token.minimum_available_mib = free
            self.sampled_at = time.monotonic()
            self.sampling = False

    def snapshot(self):
        with self.condition:
            if self.containers and not self.sampling and time.monotonic() - self.sampled_at >= 2:
                self.sampling = True
                threading.Thread(target=self._refresh, args=(tuple(self.containers),), daemon=True).start()
            return dict(shared=self.shared, available_mib=available_mib(), reserve_mib=self.reserve,
                        per_worker_mib=self.budget, pending_mib=self._pending(), max_active=self.limit,
                        max_per_gpu=self.per_gpu, waiting=len(self.waiting),
                        active={k: dict(gpu_index=t.gpu, container=t.name, phase=t.phase)
                                for k, t in self.active.items()},
                        containers={k: dict(v) for k, v in self.containers.items()})
