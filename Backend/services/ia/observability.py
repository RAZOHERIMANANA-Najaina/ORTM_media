"""Logs structurés et métriques en mémoire pour l'assistant IA.

Les évènements ne contiennent ni prompt, ni historique, ni clé, ni jeton. Les
métriques restent volontairement locales au processus : aucun nouveau service
d'infrastructure n'est requis.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter, deque
from typing import Any


logger = logging.getLogger("mada_dam.ai.assistant")


class AssistantMetrics:
    def __init__(self, max_samples: int = 1000) -> None:
        self._max_samples = max_samples
        self._counters: Counter[str] = Counter()
        self._latencies: deque[int] = deque(maxlen=max_samples)
        self._candidate_counts: deque[int] = deque(maxlen=max_samples)
        self._selected_counts: deque[int] = deque(maxlen=max_samples)
        self._lock = threading.Lock()

    def record(
        self,
        *,
        latency_ms: int | None,
        candidate_count: int,
        selected_count: int,
        fallback: bool,
        error_code: str | None = None,
        rate_limited: bool = False,
    ) -> None:
        with self._lock:
            self._counters["total_requests"] += 1
            if rate_limited:
                self._counters["rate_limit_requests"] += 1
                return
            if fallback:
                self._counters["fallback_requests"] += 1
            else:
                self._counters["successful_requests"] += 1
            if error_code:
                if "Timeout" in error_code:
                    self._counters["timeout_requests"] += 1
                if error_code in {"ValueError", "GeminiResponseError", "ValidationError"}:
                    self._counters["invalid_json_requests"] += 1
            if latency_ms is not None:
                self._latencies.append(max(0, int(latency_ms)))
            self._candidate_counts.append(max(0, candidate_count))
            self._selected_counts.append(max(0, selected_count))

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            latencies = sorted(self._latencies)
            p95 = 0
            if latencies:
                p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
            return {
                "total_requests": self._counters["total_requests"],
                "successful_requests": self._counters["successful_requests"],
                "fallback_requests": self._counters["fallback_requests"],
                "timeout_requests": self._counters["timeout_requests"],
                "invalid_json_requests": self._counters["invalid_json_requests"],
                "rate_limit_requests": self._counters["rate_limit_requests"],
                "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
                "p95_latency_ms": p95,
                "average_candidates": round(sum(self._candidate_counts) / len(self._candidate_counts), 2)
                if self._candidate_counts else 0.0,
                "average_selected_media": round(sum(self._selected_counts) / len(self._selected_counts), 2)
                if self._selected_counts else 0.0,
            }


assistant_metrics = AssistantMetrics()


def log_assistant_event(**fields: Any) -> None:
    """Émet une seule ligne JSON sans aucune donnée conversationnelle brute."""
    safe_fields = {
        key: value
        for key, value in fields.items()
        if key not in {"api_key", "token", "message", "history", "prompt", "portal_context"}
    }
    logger.info("assistant_event=%s", json.dumps(safe_fields, ensure_ascii=False, sort_keys=True))
