"""Synthetic provider and principals shared across integration tests."""

import json

import httpx

from echomind.config import Settings
from tests.responses_gateway import grounded_policy_reply

OWNER = "a" * 24
OTHER = "b" * 24
ADMIN = "c" * 24


def token(key):
    return {"Authorization": "Bearer " + key}


def live_settings(path):
    return Settings(
        mode="live",
        model="test-model",
        api_key="test-key",
        data_dir=path,
        admin_key=ADMIN,
        users={"alice": OWNER, "bob": OTHER},
        allowed_hosts=["test"],
    )


class Provider:
    def __init__(self):
        self.calls = []
        self.ticket_id = None
        self.fail_agent = False
        self.wrong_tool = False

    def __call__(self, request):
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        self.calls.append(body)
        prompt = body["messages"][-1]["content"]

        def text(s):
            return [{"type": "text", "text": s}]

        if isinstance(prompt, list):
            assert prompt[0]["type"] == "tool_result"
            blocks = text("查询结果 " + prompt[0]["content"])
        elif "You name customer support intents" in prompt:
            blocks = text('{"billing":"payment_support"}')
        elif "客服意图分析专家" in prompt:
            category = "query" if "工单" in prompt else "billing"
            if "payment_support" in prompt:
                category = "billing_payment_support"
            blocks = text(
                json.dumps(
                    {
                        "intent": category,
                        "confidence": 0.99,
                        "entities": {"order_id": ["123"], "amount": "bad", "unknown": 42},
                    }
                )
            )
        elif "搜索子查询" in prompt:
            blocks = text('["如何申请退款","退款政策"]')
        elif "按相关性打分" in prompt:
            blocks = text("[0,0,999]")
        elif "客服质量评估专家" in prompt:
            blocks = text('{"relevance":1,"accuracy":1,"completeness":1,"helpfulness":1}')
        elif "非敏感偏好" in prompt:
            blocks = text('{"preferences":["中文"]}')
        elif self.fail_agent:
            return httpx.Response(
                503,
                json={
                    "type": "error",
                    "error": {"type": "api_error", "message": "private upstream failure"},
                },
            )
        elif self.ticket_id and "tools" in body:
            blocks = [
                {
                    "type": "tool_use",
                    "id": "tool_1",
                    "name": "write" if self.wrong_tool else "ticket_status",
                    "input": {"ticket_id": self.ticket_id},
                }
            ]
        elif "[证据核验]" in body.get("system", ""):
            blocks = text(grounded_policy_reply(prompt, body["system"]))
        else:
            blocks = text("请提交退款申请并等待审核。")
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "test-model",
                "content": blocks,
                "stop_reason": "tool_use" if blocks[0]["type"] == "tool_use" else "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 10},
            },
        )
