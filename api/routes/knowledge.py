"""Public search and privileged knowledge ingestion."""

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile

from api.dependencies import Resources, admin, user
from api.schemas import BatchDocInput

router = APIRouter()


@router.post("/search", dependencies=[Depends(user)])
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


@router.post("/knowledge/add", dependencies=[Depends(admin)])
async def add(body: BatchDocInput, runtime: Resources):
    return await runtime.ingest(body.model_dump()["documents"])


@router.post("/knowledge/upload", dependencies=[Depends(admin)])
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


@router.get("/knowledge/stats", dependencies=[Depends(admin)])
async def stats(runtime: Resources):
    return {"total_chunks": await asyncio.to_thread(lambda: runtime.kb.doc_count)}
