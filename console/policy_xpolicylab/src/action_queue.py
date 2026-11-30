"""Per-policy-session action queues owned by the 211 access layer."""

from __future__ import annotations

from collections import deque
from threading import Condition

from core.models import ActionMessage


class ActionQueueClosed(RuntimeError):
    """Raised when a producer attempts to put into a closed queue."""


class ActionQueue:
    def __init__(self, policy_session_id: str) -> None:
        if not policy_session_id:
            raise ValueError("policy_session_id is required")
        self.policy_session_id = policy_session_id
        self._items: deque[ActionMessage] = deque()
        self._condition = Condition()
        self._closed = False
        self._last_sequence = 0

    def put(self, item: ActionMessage) -> None:
        if item.identity.policy_session_id != self.policy_session_id:
            raise ValueError("action belongs to another policy session")
        with self._condition:
            if self._closed:
                raise ActionQueueClosed(self.policy_session_id)
            if item.sequence <= self._last_sequence:
                raise ValueError("action sequence must increase within a session")
            self._items.append(item)
            self._last_sequence = item.sequence
            self._condition.notify()

    def get(self, timeout: float | None = None) -> ActionMessage | None:
        with self._condition:
            if not self._items and not self._closed:
                self._condition.wait(timeout)
            if self._items:
                return self._items.popleft()
            return None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._items.clear()
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def __len__(self) -> int:
        with self._condition:
            return len(self._items)
