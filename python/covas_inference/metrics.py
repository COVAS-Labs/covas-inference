from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections import deque
from typing import Any


def _put_drop_oldest(queue: asyncio.Queue[Any], item: Any) -> None:
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(item)


class _BroadcasterLogHandler(logging.Handler):
    def __init__(self, broadcaster: LogEventBroadcaster) -> None:
        super().__init__(level=logging.DEBUG)
        self._broadcaster = broadcaster

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            self._broadcaster.publish(record)


class LogEventBroadcaster:
    """Thread-safe ring-buffered pub/sub broadcaster for Python logging records over SSE."""

    def __init__(self, *, history_size: int = 200) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._history: deque[dict[str, Any]] = deque(maxlen=max(1, history_size))
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = (
            set()
        )
        self._handler: _BroadcasterLogHandler | None = None
        self._attached_logger: logging.Logger | None = None

    def attach(self, logger_name: str = "covas_inference") -> None:
        if self._handler is not None:
            return
        target = logging.getLogger(logger_name)
        if target.level == logging.NOTSET:
            target.setLevel(logging.INFO)
        handler = _BroadcasterLogHandler(self)
        target.addHandler(handler)
        self._handler = handler
        self._attached_logger = target

    def detach(self) -> None:
        if self._handler is not None and self._attached_logger is not None:
            self._attached_logger.removeHandler(self._handler)
        self._handler = None
        self._attached_logger = None

    def publish(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        structured = getattr(record, "covas_event", None)
        with self._lock:
            self._seq += 1
            event: dict[str, Any] = {
                "seq": self._seq,
                "timestamp": record.created,
                "level": record.levelname,
                "levelno": record.levelno,
                "logger": record.name,
                "message": msg,
            }
            if isinstance(structured, dict):
                event["event"] = structured
            self._history.append(event)
            stale: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []
            for sub in self._subscribers:
                loop, q = sub
                if loop.is_closed():
                    stale.append(sub)
                    continue
                try:
                    loop.call_soon_threadsafe(_put_drop_oldest, q, event)
                except RuntimeError:
                    stale.append(sub)
            for sub in stale:
                self._subscribers.discard(sub)

    def subscribe(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        tail: int = 0,
    ) -> tuple[list[dict[str, Any]], asyncio.Queue[dict[str, Any]]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            backlog = list(self._history)[-tail:] if tail > 0 else []
            self._subscribers.add((loop, q))
        return backlog, q

    def unsubscribe(
        self,
        loop: asyncio.AbstractEventLoop,
        q: asyncio.Queue[dict[str, Any]],
    ) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))
