"""ASGI entry point and terminal client for the same application service."""

import asyncio
import os
import sys
from pathlib import Path
from uuid import uuid4

import uvicorn
from pydantic import ValidationError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.factory import create_app
from api.schemas import ChatRequest
from echomind.agents.models import Request as AgentRequest
from echomind.bootstrap import Runtime
from echomind.config import Settings

app = create_app()


async def cli():
    settings = Settings.from_env()
    async with Runtime.open(settings) as runtime:
        conv = uuid4().hex
        while True:
            try:
                text = await asyncio.to_thread(input, "你> ")
            except EOFError:
                break
            if text.strip().lower() in {"exit", "quit", "退出"}:
                break
            try:
                body = ChatRequest(message=text)
                answer = await runtime.chat.answer(AgentRequest(body.message, "cli:" + conv, conv))
                print(answer["response"])
            except (ValidationError, TimeoutError):
                print("请检查输入或稍后重试")


if __name__ == "__main__":
    if "--cli" in sys.argv:
        asyncio.run(cli())
    else:
        uvicorn.run(
            app, host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "8000"))
        )
