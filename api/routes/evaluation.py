"""Run an isolated evaluation with bounded concurrency."""

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import Resources, admin
from api.schemas import EvalRunInput
from echomind.evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES
from echomind.evaluation.models import IntentTestCase

router = APIRouter()


@router.post("/eval/run", dependencies=[Depends(admin)])
async def evaluate(runtime: Resources, body: EvalRunInput | None = None):
    settings = runtime.settings
    body = body or EvalRunInput()
    cases = (
        DEFAULT_INTENT_CASES
        if body.intent_cases is None
        else [
            IntentTestCase(
                c.message,
                c.expected_intent.value,
                c.context.model_dump() if c.context else None,
            )
            for c in body.intent_cases
        ]
    )
    dialogs = (
        DEFAULT_DIALOG_CASES
        if body.dialog_cases is None
        else [c.model_dump(exclude_none=True) for c in body.dialog_cases]
    )
    if not cases and not dialogs:
        raise HTTPException(422, "评测集为空")
    if settings.mode == "demo" and any(not d.get("expected") for d in dialogs):
        raise HTTPException(422, "演示模式每轮需一个 expected 关键词")
    if runtime.eval_lock.locked():
        raise HTTPException(429, "已有评测正在运行")
    async with runtime.eval_lock:
        try:
            report = await asyncio.wait_for(runtime.evaluator().run(cases, dialogs), timeout=180)
        except TimeoutError as exc:
            raise HTTPException(504, "评测超时") from exc
    return {"judge": "keyword" if settings.mode == "demo" else "llm", **asdict(report)}
