"""EchoMind HTTP and CLI entry points."""

import asyncio
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from secrets import compare_digest
from typing import Annotated, Literal
from uuid import uuid4

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.agent_orchestrator import Request as AgentRequest
from api.schemas import BatchDocInput, Change, ChatRequest, ChatResponse, EvalRunInput
from api.service import Runtime
from core.settings import Settings
from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, IntentTestCase
from tools.tickets import Conflict

logger = logging.getLogger(__name__)
auth = HTTPBearer(auto_error=False)
Credential = Annotated[HTTPAuthorizationCredentials | None, Depends(auth)]


def get_runtime(request: Request) -> Runtime:
    runtime = getattr(request.app.state, "runtime", None)
    if not runtime:
        raise HTTPException(503, "服务未就绪")
    return runtime


Resources = Annotated[Runtime, Depends(get_runtime)]


def user(runtime: Resources, cred: Credential):
    if not runtime.settings.users:
        return None
    if cred and cred.credentials.isascii():
        for name, key in runtime.settings.users.items():
            if compare_digest(key, cred.credentials):
                return name
    raise HTTPException(401, "需要用户令牌", headers={"WWW-Authenticate": "Bearer"})


def admin(runtime: Resources, cred: Credential):
    key = runtime.settings.admin_key
    if key and not (cred and cred.credentials.isascii() and compare_digest(key, cred.credentials)):
        raise HTTPException(403, "需要管理员权限")
    return "admin"


def create_app(settings: Settings | None = None, *, client=None, chroma_client=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        async with Runtime.open(settings, client, chroma_client=chroma_client) as runtime:
            app.state.runtime = runtime
            try:
                yield
            finally:
                app.state.runtime = None

    app = FastAPI(title="EchoMind 智能客服", version="2.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Authorization", "Content-Type"],
    )
    if settings.allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    protected = [Depends(admin)]

    @app.middleware("http")
    async def trace(request: Request, call_next):
        request.state.request_id = uuid4().hex
        content_length = request.headers.get("content-length")
        if (
            content_length
            and content_length.isdigit()
            and int(content_length) > settings.max_request_bytes
        ):
            response = JSONResponse(
                {"detail": "请求体超过限制", "request_id": request.state.request_id}, 413
            )
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error("request_id=%s failure=%s", request.state.request_id, type(exc).__name__)
            response = JSONResponse(
                {"detail": "请求处理失败", "request_id": request.state.request_id}, 500
            )
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), geolocation=(), microphone=()"
        )
        if settings.mode == "live" and (
            request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").lower() == "https"
        ):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {"detail": [{"loc": err["loc"], "type": err["type"]} for err in exc.errors()]}, 422
        )

    @app.get("/health")
    async def health():
        return {"status": "ok", "mode": settings.mode}

    @app.get("/ready")
    async def ready(runtime: Resources):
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

    @app.post("/chat", response_model=ChatResponse)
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

    @app.get("/tickets", dependencies=protected)
    async def queue(
        runtime: Resources,
        status: Literal["open", "in_progress", "resolved"] = "open",
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0, le=1000000),
    ):
        return await asyncio.to_thread(runtime.tickets.queue, status, limit, offset)

    @app.get("/tickets/{ticket_id}")
    async def ticket(
        ticket_id: str, runtime: Resources, principal: Annotated[str | None, Depends(user)]
    ):
        try:
            return await asyncio.to_thread(runtime.tickets.get, ticket_id, principal)
        except KeyError as exc:
            raise HTTPException(404, "工单不存在") from exc

    @app.patch("/tickets/{ticket_id}")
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

    @app.post("/search", dependencies=[Depends(user)])
    async def search(
        runtime: Resources,
        query: str = Query(min_length=1, max_length=500),
        top_k: int = Query(default=5, ge=1, le=20),
    ):
        if not query.strip():
            raise HTTPException(422, "查询不能为空")
        result = await runtime.tools.search_with_rewrite("knowledge_search", query.strip(), top_k)
        if not result.success:
            raise HTTPException(503, "检索不可用")
        response = {"query": query, "results": result.data, "reranked": result.reranked}
        if answer_ranking := getattr(result, "answer_ranking", None):
            response["answer_ranking"] = answer_ranking
        return response

    @app.get("/skills", dependencies=protected)
    async def skills(runtime: Resources):
        return runtime.skills.summary()

    @app.post("/skills/reload", dependencies=protected)
    async def reload_skills(runtime: Resources):
        await asyncio.to_thread(runtime.skills.reload)
        if runtime.skills.errors:
            raise HTTPException(422, "技能解析失败，保留上次加载结果")
        return runtime.skills.summary()

    @app.post("/knowledge/add", dependencies=protected)
    async def add(body: BatchDocInput, runtime: Resources):
        return await runtime.ingest(body.model_dump()["documents"])

    @app.post("/knowledge/upload", dependencies=protected)
    async def upload(file: UploadFile, runtime: Resources):
        name = Path(file.filename or "")
        if name.suffix.lower() not in {".json", ".md", ".txt"}:
            raise HTTPException(415, "仅支持 JSON、Markdown 或纯文本")
        limit = 10 * 1024 * 1024
        content = await file.read(limit + 1)
        if len(content) > limit:
            raise HTTPException(413, "文件超过 10 MiB")
        try:
            text = content.decode("utf-8-sig")
            docs = (
                json.loads(text)
                if name.suffix.lower() == ".json"
                else [{"title": name.stem, "content": text}]
            )
            body = BatchDocInput(documents=docs)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(400, "请检查 UTF-8 编码、文档格式及长度") from exc
        return await runtime.ingest(body.model_dump()["documents"])

    @app.get("/knowledge/stats", dependencies=protected)
    async def stats(runtime: Resources):
        return {"total_chunks": await asyncio.to_thread(lambda: runtime.kb.doc_count)}

    @app.get("/monitor", dependencies=protected)
    async def monitor(runtime: Resources):
        return runtime.monitor.summary()

    @app.get("/metrics")
    async def metrics(runtime: Resources):
        return Response(
            generate_latest(runtime.monitor.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    @app.post("/eval/run", dependencies=protected)
    async def evaluate(runtime: Resources, body: EvalRunInput | None = None):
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
                report = await asyncio.wait_for(
                    runtime.evaluator().run(cases, dialogs), timeout=180
                )
            except TimeoutError as exc:
                raise HTTPException(504, "评测超时") from exc
        return {"judge": "keyword" if settings.mode == "demo" else "llm", **asdict(report)}

    return app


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
