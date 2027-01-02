"""Bind the authenticated principal before accepting a chat turn."""

from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request

from api.dependencies import Resources, user
from api.schemas import ChatRequest, ChatResponse
from echomind.agents.models import Request as AgentRequest

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    request: Request,
    runtime: Resources,
    principal: Annotated[str | None, Depends(user)],
):
    conv = req.conv_id or uuid4().hex
    name = principal or req.user_id
    if principal and req.user_id not in ("anonymous", principal):
        raise HTTPException(403, "身份与用户不符")
    if name == "anonymous":
        name = "guest:" + conv
    try:
        return await runtime.chat.answer(
            AgentRequest(req.message, name, conv, request_id=request.state.request_id)
        )
    except TimeoutError as exc:
        raise HTTPException(504, "对话超时，请稍后重试") from exc
