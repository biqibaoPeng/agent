"""Bridge EchoMind's small messages interface to the OpenAI Responses API."""

import json
import re
import ssl
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx


class ResponsesError(RuntimeError):
    """Never forward request headers, messages or upstream error bodies."""

    def __init__(
        self, status: int | None = None, *, category: str | None = None, transient: bool = False
    ):
        self.status = status
        self.category = category
        self.transient = transient
        summary = f"Responses HTTP {status}" if status else "Invalid or unavailable Responses API"
        super().__init__(summary + (f" ({category})" if category else ""))


@dataclass(frozen=True)
class ToolUse:
    id: str
    name: str
    input: dict
    # With store=false a reasoning model needs its own output items on the next turn.
    # Keep them attached to this request, never on the shared client.
    replay: list[dict] = field(repr=False)
    type: Literal["tool_use"] = "tool_use"


@dataclass
class Reply:
    content: list[dict | ToolUse]


def _input(messages: list[dict]) -> list[dict]:
    """The application sends one user prompt and at most one tool exchange."""
    if (
        len(messages) not in (1, 3)
        or messages[0]["role"] != "user"
        or not isinstance(messages[0]["content"], str)
    ):
        raise ValueError("unsupported messages")
    items = [messages[0]]
    if len(messages) == 3:
        assistant, result = messages[1:]
        calls = [block for block in assistant["content"] if isinstance(block, ToolUse)]
        if (
            assistant["role"] != "assistant"
            or result["role"] != "user"
            or len(calls) != 1
            or len(result["content"]) != 1
        ):
            raise ValueError("invalid tool exchange")
        call, output = calls[0], result["content"][0]
        if (
            output["type"] != "tool_result"
            or output["tool_use_id"] != call.id
            or not isinstance(output["content"], str)
        ):
            raise ValueError("unmatched tool result")
        items.extend(call.replay)
        items.append(
            {"type": "function_call_output", "call_id": call.id, "output": output["content"]}
        )
    return items


def _reply(data: dict, tools: list[dict]) -> Reply:
    if not isinstance(data, dict) or data.get("status") != "completed" or data.get("error"):
        raise ResponsesError()
    output = data.get("output")
    if not isinstance(output, list):
        raise ResponsesError()
    blocks = []
    called = False
    for item in output:
        kind = item["type"]
        if kind == "reasoning":
            continue
        if kind == "function_call":
            if called or not tools or item["name"] != tools[0]["name"]:
                raise ResponsesError()
            arguments = json.loads(item["arguments"])
            if (
                not isinstance(arguments, dict)
                or not isinstance(item["call_id"], str)
                or not item["call_id"]
            ):
                raise ResponsesError()
            blocks.append(ToolUse(item["call_id"], item["name"], arguments, output))
            called = True
        elif kind == "message" and item.get("role") == "assistant":
            for part in item["content"]:
                if part["type"] != "output_text" or not isinstance(part["text"], str):
                    raise ResponsesError()
                if part["text"].strip():
                    blocks.append({"type": "text", "text": part["text"]})
        else:
            raise ResponsesError()
    if not blocks or (tools and not called):
        raise ResponsesError()
    return Reply(blocks)


_ERROR_CATEGORIES = frozenset(
    {
        "invalid_api_key",
        "invalid_token",
        "authentication_error",
        "unauthorized",
        "permission_denied",
        "insufficient_quota",
        "rate_limit_exceeded",
        "model_not_found",
        "unsupported_model",
        "invalid_request_error",
    }
)


async def _error_category(response: httpx.Response) -> str | None:
    """Keep only a known API error code. A gateway message can contain the key."""
    if "json" not in response.headers.get("content-type", "").lower():
        return None
    body = bytearray()
    try:
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > 8192:
                return None
            body.extend(chunk)
        data = json.loads(body)
    except (ValueError, RecursionError, httpx.HTTPError):
        return None
    if isinstance(data, dict):
        error = data.get("error", data)
        if isinstance(error, dict):
            for field in ("code", "type"):
                value = error.get(field)
                if isinstance(value, str) and value.lower() in _ERROR_CATEGORIES:
                    return value.lower()
    return None


async def _read_response(response: httpx.Response) -> dict:
    if not response.is_success:
        raise ResponsesError(response.status_code, category=await _error_category(response))
    if "text/event-stream" not in response.headers.get("content-type", ""):
        return json.loads(await response.aread())
    # Only a completed event is authoritative. Never expose partial text or execute
    # a tool based on a delta if the stream is cancelled or truncated.
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        if event["type"] == "response.completed":
            return event["response"]
        if event["type"] in {"response.failed", "response.incomplete", "error"}:
            break
    raise ResponsesError()


class OpenAIResponsesClient:
    """One connection pool per application lifespan. No provider-side conversation state."""

    def __init__(self, *, api_key: str, base_url: str, transport=None):
        self.requests = 0
        self.completed = 0
        self.usage = {"reported_requests": 0, "input_tokens": 0, "output_tokens": 0}
        self.response_models: set[str] = set()
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": "Bearer " + api_key},
            follow_redirects=False,
            trust_env=httpx.URL(base_url).host not in {"127.0.0.1", "::1", "localhost"},
            verify=ssl.create_default_context(),
            transport=transport,
            timeout=httpx.Timeout(25, connect=8),
        )

    @property
    def messages(self):
        return self

    async def close(self):
        await self._http.aclose()

    async def create(
        self,
        *,
        model: str,
        messages: list[dict],
        max_tokens: int,
        system: str = "",
        tools: list[dict] | None = None,
        temperature: float | None = None,
    ) -> Reply:
        # Reasoning models count hidden tokens and may reject temperature.
        body: dict[str, Any] = {
            "model": model,
            "input": _input(messages),
            "instructions": system,
            "store": False,
            "stream": True,
            "max_output_tokens": max_tokens + 768,
        }
        if tools:
            if len(tools) != 1 or tools[0]["name"] != "ticket_status":
                raise ValueError("only ticket_status is supported")
            tool = tools[0]
            body.update(
                tools=[
                    {
                        "type": "function",
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["input_schema"],
                        "strict": True,
                    }
                ],
                tool_choice={"type": "function", "name": tool["name"]},
                parallel_tool_calls=False,
                include=["reasoning.encrypted_content"],
            )
        self.requests += 1
        try:
            async with self._http.stream("POST", "responses", json=body) as response:
                data = await _read_response(response)
                reply = _reply(data, tools or [])
                usage = data.get("usage")
                if isinstance(usage, dict) and all(
                    type(usage.get(k)) is int and usage[k] >= 0
                    for k in ("input_tokens", "output_tokens")
                ):
                    self.usage["reported_requests"] += 1
                    for k in ("input_tokens", "output_tokens"):
                        self.usage[k] += usage[k]
                returned = data.get("model")
                if (
                    isinstance(returned, str)
                    and re.fullmatch(r"[\w./:-]{1,128}", returned)
                    and len(self.response_models) < 16
                ):
                    self.response_models.add(returned)
                self.completed += 1
                return reply
        except (httpx.TimeoutException, httpx.NetworkError):
            raise ResponsesError(transient=True) from None
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            raise ResponsesError() from None
