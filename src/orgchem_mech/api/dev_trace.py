"""Thread-safe in-memory backend I/O trace store for Developer Mode (Ctrl+1)."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import threading
from typing import Any
import uuid


class DevTraceStore:
    """Stores recent backend API & LLM prompt/response/validation traces (API keys stripped)."""

    def __init__(self, maxlen: int = 60) -> None:
        self._lock = threading.Lock()
        self._items: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def record(
        self,
        *,
        kind: str,
        title: str,
        status: str,
        latency_ms: int | None = None,
        endpoint: str = "",
        model: str = "",
        input_payload: Any = None,
        raw_output: Any = None,
        parsed_output: Any = None,
        diagnostics: list[str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "id": uuid.uuid4().hex[:10],
            "timestamp": datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S"),
            "kind": kind,
            "title": title,
            "status": status,
            "latency_ms": latency_ms,
            "endpoint": endpoint,
            "model": model,
            "input_payload": input_payload,
            "raw_output": raw_output,
            "parsed_output": parsed_output,
            "diagnostics": diagnostics or [],
            "meta": meta or {},
        }
        with self._lock:
            self._items.appendleft(entry)
        return entry

    def list_traces(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._items)[:limit]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


DEV_TRACE_STORE = DevTraceStore()
