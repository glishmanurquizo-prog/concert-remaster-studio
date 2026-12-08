"""WebSocket broadcast hub with SQLite WAL ``app_events`` replay by ``last_seq`` (ADR-07)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import WebSocket

from apps.api.db.connection import StudioDatabase


class StudioWebSocketHub:
    """Persists studio events to SQLite WAL and fans them out to live WebSocket clients."""

    def __init__(self, db: StudioDatabase) -> None:
        self.db = db
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket, *, last_seq: int = 0) -> None:
        """Accept connection, replay missed ``app_events`` where ``seq > last_seq``, and register."""
        await websocket.accept()
        missed = self.db.fetch_events_since(last_seq=last_seq)
        for event in missed:
            await websocket.send_json(event)
        async with self._lock:
            self._clients.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    async def emit(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        tag: str = "SYSTEM",
    ) -> dict[str, Any]:
        """Persist event to ``app_events`` (redacting secrets) and push to all active clients."""
        event = self.db.append_event(event_type, payload, tag=tag)
        async with self._lock:
            clients = list(self._clients)

        stale: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(event)
            except Exception:
                stale.append(ws)

        if stale:
            async with self._lock:
                for ws in stale:
                    self._clients.discard(ws)
        return event

    async def emit_log(self, tag: str, message: str, level: str = "INFO") -> dict[str, Any]:
        """Emit a tagged ``log.line`` event (``STAGE-1``, ``GPU``, ``STAGE-3``, ``QA``, ``KILLSWITCH``)."""
        return await self.emit(
            "log.line",
            {"tag": tag, "level": level, "message": message},
            tag=tag,
        )
