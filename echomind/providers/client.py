"""Shared messages interface for Anthropic and the Responses adapter."""

import asyncio
from typing import Any, Iterable, List

from anthropic import AsyncAnthropic

from echomind.providers.openai_responses import OpenAIResponsesClient

ModelClient = AsyncAnthropic | OpenAIResponsesClient


async def before_deadline(until, operation, *args, **kwargs):
    """Run an optional operation, or return None when its own time allowance runs out.

    The callback must return a non-None value. Caller cancellation and unrelated
    TimeoutErrors (including the outer chat timeout) must continue to propagate.
    """
    if until is None:
        return await operation(*args, **kwargs)
    if asyncio.get_running_loop().time() >= until:
        return None
    timer = asyncio.timeout_at(until)
    try:
        async with timer:
            return await operation(*args, **kwargs)
    except TimeoutError:
        if not timer.expired():
            raise
        return None


def extract_text_content(content: Iterable[Any]) -> str:
    """Return text blocks from Anthropic-style response content."""
    texts: List[str] = []
    for block in content or []:
        if isinstance(block, str):
            texts.append(block)
            continue

        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if isinstance(block, dict):
            block_type = block.get("type", block_type)
            text = block.get("text", text)

        if isinstance(text, str) and (block_type in (None, "text")):
            texts.append(text)

    return "\n".join(t for t in texts if t)
