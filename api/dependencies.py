"""Runtime injection and per-request user and administrator checks."""

from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from echomind.bootstrap import Runtime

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
