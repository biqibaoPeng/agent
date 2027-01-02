"""Manage skills, monitoring and Prometheus metrics."""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.dependencies import Resources, admin

router = APIRouter()


@router.get("/skills", dependencies=[Depends(admin)])
async def skills(runtime: Resources):
    return runtime.skills.summary()


@router.post("/skills/reload", dependencies=[Depends(admin)])
async def reload_skills(runtime: Resources):
    await asyncio.to_thread(runtime.skills.reload)
    if runtime.skills.errors:
        raise HTTPException(422, "技能解析失败，保留上次加载结果")
    return runtime.skills.summary()


@router.get("/monitor", dependencies=[Depends(admin)])
async def monitor(runtime: Resources):
    return runtime.monitor.summary()


@router.get("/metrics")
async def metrics(runtime: Resources):
    return Response(
        generate_latest(runtime.monitor.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
    )
