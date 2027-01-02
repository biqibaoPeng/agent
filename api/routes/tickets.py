"""Owner-visible tickets and administrator queue transitions."""

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from api.dependencies import Resources, admin, user
from api.schemas import Change
from echomind.support.tickets import Conflict

router = APIRouter()


@router.get("/tickets", dependencies=[Depends(admin)])
async def queue(
    runtime: Resources,
    status: Literal["open", "in_progress", "resolved"] = "open",
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0, le=1000000),
):
    return await asyncio.to_thread(runtime.tickets.queue, status, limit, offset)


@router.get("/tickets/{ticket_id}")
async def ticket(
    ticket_id: str, runtime: Resources, principal: Annotated[str | None, Depends(user)]
):
    try:
        return await asyncio.to_thread(runtime.tickets.get, ticket_id, principal)
    except KeyError as exc:
        raise HTTPException(404, "工单不存在") from exc


@router.patch("/tickets/{ticket_id}")
async def process(
    ticket_id: str,
    body: Change,
    runtime: Resources,
    actor: Annotated[str, Depends(admin)],
):
    try:
        return await asyncio.to_thread(
            runtime.tickets.change, ticket_id, body.version, body.status, actor
        )
    except KeyError as exc:
        raise HTTPException(404, "工单不存在") from exc
    except Conflict as exc:
        raise HTTPException(409, "版本或状态不匹配，请刷新工单") from exc
