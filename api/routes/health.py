"""Liveness and readiness probes."""

import asyncio

from fastapi import APIRouter, HTTPException, Request

from api.dependencies import Resources

router = APIRouter()


@router.get("/health")
async def health(request: Request):
    settings = request.app.state.settings
    return {"status": "ok", "mode": settings.mode}


@router.get("/ready")
async def ready(runtime: Resources):
    settings = runtime.settings
    try:
        await asyncio.wait_for(runtime.memory.ping(), timeout=3)
    except Exception as exc:
        raise HTTPException(503, "存储服务未就绪") from exc
    return {
        "status": "ready",
        "mode": settings.mode,
        "redis": "connected" if settings.redis_url else "local",
        "chroma": "server" if settings.chroma_host else "embedded",
    }
