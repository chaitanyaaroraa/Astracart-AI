"""Per-session ring buffer of the last N turns. Full history lives in DB."""
from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Deque

from backend.config import settings


class ShortTermMemory:
    def __init__(self, window: int | None = None) -> None:
        # Clamp to 3..5 — never over-stuff or starve the LLM with prior turns.
        raw = window if window is not None else settings.MEMORY_WINDOW
        self._window = max(3, min(5, int(raw)))
        self._sessions: dict[str, Deque[dict]] = {}
        self._lock = Lock()

    def add(self, session_id: str, user: str, assistant: str) -> None:
        with self._lock:
            buf = self._sessions.setdefault(session_id, deque(maxlen=self._window))
            buf.append({"user": user, "assistant": assistant})

    def get(self, session_id: str) -> list[dict]:
        with self._lock:
            return list(self._sessions.get(session_id, deque()))


memory = ShortTermMemory()
