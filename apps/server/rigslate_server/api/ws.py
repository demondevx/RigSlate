"""WebSocket telemetry endpoint for live render and engine status events."""

from __future__ import annotations

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from rigslate_server.api.deps import get_ws_state
from rigslate_server.security import is_allowed_loopback_origin

router = APIRouter(tags=["ws"])


def _is_ping_message(raw_message: str) -> bool:
    stripped = raw_message.strip()
    if stripped.lower() == "ping":
        return True
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return False
        if isinstance(parsed, dict) and parsed.get("type") == "ping":
            return True
    return False


@router.websocket("/ws/events")
async def events_websocket(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin")
    if origin is not None and not is_allowed_loopback_origin(origin):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    state = get_ws_state(websocket)
    await state.hub.connect(websocket)
    try:
        health = await state.adapter.health()
        await websocket.send_json(
            {
                "type": "engine.health",
                "payload": {
                    "connected": health.connected,
                    "vram_used_mb": health.vram_used_mb,
                    "vram_total_mb": health.vram_total_mb,
                },
            }
        )

        while True:
            message = await websocket.receive_text()
            if _is_ping_message(message):
                await websocket.send_json({"type": "pong", "payload": {}})
    except (WebSocketDisconnect, RuntimeError, OSError):
        return
    finally:
        await state.hub.disconnect(websocket)
