"""Render queue inspection and take cancellation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from rigslate_server.api.deps import AppState, format_take_out, get_state
from rigslate_server.schemas import QueueStateOut, TakeOut

router = APIRouter(prefix="/api/v1", tags=["queue"])

_ACTIVE_STATUSES = frozenset({"preparing", "running", "postprocessing"})


@router.get("/queue", response_model=QueueStateOut)
async def get_queue_state(state: AppState = Depends(get_state)) -> QueueStateOut:
    rows = await state.repo.list_queue_takes()
    active: TakeOut | None = None
    pending: list[TakeOut] = []

    for row in rows:
        take = format_take_out(row)
        if active is None and take.status in _ACTIVE_STATUSES:
            active = take
        elif take.status == "queued":
            pending.append(take)

    return QueueStateOut(active=active, pending=pending)


@router.post("/takes/{take_id}/cancel", response_model=TakeOut)
async def cancel_take(
    take_id: str,
    state: AppState = Depends(get_state),
) -> TakeOut:
    updated = await state.worker.cancel_take(take_id)
    return format_take_out(updated)
