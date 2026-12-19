"""Share short-lived load signals between policy processes on one host."""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass, field
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import time
import uuid


def retry_after_seconds(value: str | None) -> float:
    """Accept delta seconds and HTTP dates. Never save arbitrary response headers."""
    if not value:
        return 0.
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError, OSError):
            return 0.
    return seconds if math.isfinite(seconds) and seconds > 0 else 0.


@dataclass
class Window:
    leases: dict[str, float] = field(default_factory=dict)
    limited_until: float = 0.
    next_start: float = 0.
    recovered: float = 0.
    last: float = 0.

    def reserve(self, now, token, timeout, cap, failed_at=0., retry_at=0.):
        """Return a polling delay, or reserve one request until completion."""
        self.leases = {k: v for k, v in self.leases.items() if v > now}
        if now < self.next_start:
            return min(2., self.next_start - now)
        # A response for a request already in flight when we were limited
        # does not prove that the gateway has resumed admitting requests.
        if now < retry_at and self.recovered <= failed_at:
            return min(2., retry_at - now)
        if now < self.limited_until:
            if len(self.leases) >= cap:
                return .45
            self.next_start = now + .4
        self.leases[token] = now + timeout + 5.
        return 0.

    def complete(self, now, token, started, code, retry_after):
        self.leases.pop(token, None)
        if code == 429:
            self.next_start = max(self.next_start, now + max(.4, retry_after))
            self.limited_until = max(self.limited_until, self.next_start + 15.)
        elif code == 200:
            self.recovered = max(self.recovered, started)


class GatewayPacer:
    """One lease per active actor. No lock is held while sleeping or doing HTTP."""

    def __init__(self, path, cap):
        self.path, self.cap = path, cap
        self.token = uuid.uuid4().hex
        self.started = 0.

    @classmethod
    def create(cls, url, model, key):
        try:
            cap = int(os.environ.get("GCWM_OVERLOAD_CONCURRENCY", "5"))
            if cap <= 0:
                return None
            root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "gcwm-pacing"
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            identity = json.dumps([url, model, key]).encode()
            name = hashlib.sha256(identity).hexdigest()
            return cls(root / (name + ".sqlite3"), cap)
        except (OSError, ValueError, RuntimeError):
            return None

    def _update(self, action):
        try:
            with closing(sqlite3.connect(self.path, timeout=.1)) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS pacing(id INTEGER PRIMARY KEY, data TEXT)")
                row = db.execute("SELECT data FROM pacing WHERE id=1").fetchone()
                w = Window(**json.loads(row[0])) if row else Window()
                now = time.monotonic()
                if now < w.last:  # monotonic epoch changed after a reboot
                    w = Window()
                w.last = now
                result = action(w, now)
                db.execute("REPLACE INTO pacing VALUES (1,?)", (json.dumps(asdict(w)),))
                db.commit()
                return result
        except (sqlite3.Error, ValueError, TypeError, OSError):
            # A read-only cache or unavailable coordinator cannot kill an episode.
            return None

    def reserve(self, timeout, failed_at, retry_at):
        def claim(w, now):
            self.started = now
            return w.reserve(now, self.token, timeout, self.cap, failed_at, retry_at)

        delay = self._update(claim)
        if delay is None:
            return max(0., retry_at - time.monotonic())
        return delay + random.uniform(.01, .15) if delay else 0.

    def complete(self, code, retry_after):
        self._update(lambda w, now: w.complete(now, self.token, self.started, code, retry_after))
