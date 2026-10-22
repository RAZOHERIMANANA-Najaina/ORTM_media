"""Limitation locale et bornée des requêtes de l'assistant.

Le projet ne possède pas de cache distribué. Cette implémentation protège donc
chaque processus FastAPI sans introduire Redis ni faire croire à une limite
globale en environnement multi-workers.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    """Compteur par identité sur une fenêtre glissante d'une minute."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def consume(
        self,
        key: str,
        limit: int,
        *,
        now: float | None = None,
    ) -> tuple[bool, int]:
        """Enregistre une requête et renvoie ``(autorisee, retry_after)``."""
        if limit <= 0:
            return True, 0

        current_time = time.monotonic() if now is None else now
        cutoff = current_time - self.window_seconds
        with self._lock:
            events = self._events[key]
            while events and events[0] <= cutoff:
                events.popleft()

            if len(events) >= limit:
                retry_after = max(1, int(events[0] + self.window_seconds - current_time) + 1)
                return False, retry_after

            events.append(current_time)
            return True, 0


assistant_rate_limiter = SlidingWindowRateLimiter()
