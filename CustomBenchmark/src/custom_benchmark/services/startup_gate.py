"""Bound cold Kit/RTX initialization, not the number of ready workstations."""
from collections import Counter
import threading


class StartupLease:
    def __init__(self, gate, gpu):
        self.gate, self.gpu = gate, gpu
        self.released = False
        self.quarantined = False

    def release(self):
        with self.gate.condition:
            if not self.released and not self.quarantined:
                self.released = True
                self.gate.active[self.gpu] -= 1
                self.gate.condition.notify_all()


class StartupGate:
    def __init__(self, limit=2, per_gpu=1):
        if limit < 1 or per_gpu < 1:
            raise ValueError("Startup concurrency limits must be positive")
        self.limit, self.per_gpu = limit, per_gpu
        self.condition = threading.Condition()
        self.active = Counter()
        self.waiters = []

    def acquire(self, gpu, cancel):
        ticket = object()
        with self.condition:
            self.waiters.append((ticket, gpu))
            try:
                while not cancel.is_set():
                    # FIFO among eligible GPUs: a busy GPU must not block others.
                    eligible = next((t for t, g in self.waiters if self.active[g] < self.per_gpu), None)
                    if eligible is ticket and sum(self.active.values()) < self.limit:
                        self.active[gpu] += 1
                        return StartupLease(self, gpu)
                    self.condition.wait(timeout=0.25)
                return None
            finally:
                self.waiters.remove((ticket, gpu))
                self.condition.notify_all()
