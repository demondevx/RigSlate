"""WebSocket event broadcast hub with per-take preview frame throttling."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import WebSocketException

logger = logging.getLogger(__name__)

PREVIEW_EVENT_TYPE = "job.preview"
STATE_CHANGED_EVENT_TYPE = "job.state_changed"
DEFAULT_PREVIEW_MIN_INTERVAL_SEC = 0.45
TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})


class EventHub:
    """Manages active WebSocket clients and broadcasts structured telemetry envelopes."""

    def __init__(self, preview_min_interval_sec: float = DEFAULT_PREVIEW_MIN_INTERVAL_SEC) -> None:
        self._connections: dict[int, WebSocket] = {}
        self._lock = asyncio.Lock()
        self._preview_min_interval_sec = preview_min_interval_sec
        self._last_preview_at: dict[str, float] = {}

    @property
    def active_connections(self) -> int:
        return len(self._connections)

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._connections[id(ws)] = ws

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.pop(id(ws), None)

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        async with self._lock:
            if event_type == PREVIEW_EVENT_TYPE:
                take_id = payload.get("take_id")
                if isinstance(take_id, str):
                    now = time.monotonic()
                    last_sent = self._last_preview_at.get(take_id)
                    # Cap live preview frames to <= 2 fps per take to keep UI and loopback light.
                    if last_sent is not None and (now - last_sent) < self._preview_min_interval_sec:
                        return
                    self._last_preview_at[take_id] = now
            elif event_type == STATE_CHANGED_EVENT_TYPE:
                take_id = payload.get("take_id")
                status = payload.get("status")
                if isinstance(take_id, str) and status in TERMINAL_TAKE_STATUSES:
                    self._last_preview_at.pop(take_id, None)

            targets = list(self._connections.items())

        if not targets:
            return

        envelope: dict[str, Any] = {"type": event_type, "payload": payload}
        dead_ids: list[int] = []

        for conn_id, socket in targets:
            try:
                await socket.send_json(envelope)
            except (WebSocketDisconnect, WebSocketException, RuntimeError, OSError):
                logger.debug(
                    "Pruning disconnected WebSocket client",
                    extra={"conn_id": conn_id, "event_type": event_type},
                )
                dead_ids.append(conn_id)

        if dead_ids:
            async with self._lock:
                for conn_id in dead_ids:
                    self._connections.pop(conn_id, None)
