"""HTTP policy, request tracing and sanitized error responses."""

import logging
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from echomind.config import Settings

logger = logging.getLogger(__name__)


def configure_http(app: FastAPI, settings: Settings) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Authorization", "Content-Type"],
    )
    if settings.allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)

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
