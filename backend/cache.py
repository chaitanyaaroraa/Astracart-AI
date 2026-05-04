"""Persistent answer cache. Key = sha256(question.lower().strip()).

Cross-session intentional: identical catalog questions deserve identical
answers regardless of who asked. Combined with the model-fallback chain in
`agent.py`, this gives an effectively unlimited request budget.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_DEFAULT_TTL = 30 * 24 * 60 * 60  # 30 days


class AnswerCache:
    def __init__(self, path: Path, ttl_seconds: int = _DEFAULT_TTL) -> None:
        self.path = Path(path)
        self.ttl = ttl_seconds
        self._data: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._load()

    @staticmethod
    def _key(question: str) -> str:
        return hashlib.sha256(question.lower().strip().encode("utf-8")).hexdigest()

    def get(self, question: str) -> dict[str, Any] | None:
        k = self._key(question)
        with self._lock:
            entry = self._data.get(k)
            if not entry:
                return None
            if time.time() - entry.get("t", 0) > self.ttl:
                self._data.pop(k, None)
                return None
            log.info("Answer cache HIT %s", k[:8])
            return entry["v"]

    def put(self, question: str, value: dict[str, Any]) -> None:
        k = self._key(question)
        with self._lock:
            self._data[k] = {"t": time.time(), "v": value, "q": question[:200]}
            self._save_locked()

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._save_locked()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
            log.info("Answer cache loaded: %d entries.", len(self._data))
        except Exception as exc:  # pragma: no cover
            log.warning("Could not load answer cache (%s) — starting empty.", exc)
            self._data = {}

    def _save_locked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self._data, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:  # pragma: no cover
            log.warning("Could not persist answer cache (%s).", exc)
