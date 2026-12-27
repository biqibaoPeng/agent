"""Local Responses protocol test double. Its canned scores say nothing about model quality."""

import json
import re
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def text_output(text):
    return [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    ]


def grounded_policy_reply(prompt, system):
    """Produce the structured fixture from the passage actually included in the request."""
    docs = json.loads(prompt.split("\n", 2)[1])["documents"]
    billing = "账单服务专家" in system
    title, hint = ("退款政策", "工作日内审核") if billing else ("配送说明", "标准配送")
    if billing and "核验以下子问题" in system:
        hint = "已发货"
    for index, doc in enumerate(docs):
        if doc["title"] != title:
            continue
        for sentence in doc["content"].split("。"):
            if hint in sentence:
                return json.dumps(
                    {
                        "sufficient": True,
                        "answer": sentence + "。",
                        "evidence": [{"index": index, "quote": sentence}],
                    }
                )
    return json.dumps({"sufficient": False, "answer": "", "evidence": []})


def function_output(ticket_id, call_id="call_1", name="ticket_status"):
    return [
        {"type": "reasoning", "summary": [], "encrypted_content": "stub-" + call_id},
        {
            "type": "function_call",
            "call_id": call_id,
            "name": name,
            "arguments": json.dumps({"ticket_id": ticket_id}),
        },
    ]


class Gateway:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.bad_tool = False

    def reply(self, body):
        inputs = body["input"]
        prompt = inputs[0]["content"]
        if inputs[-1].get("type") == "function_call_output":
            return text_output("当前工单状态为 " + inputs[-1]["output"])
        if "tools" in body:
            ticket = re.search("[0-9a-f]{32}", prompt)[0]
            return function_output(
                ticket, "call_" + ticket, "other" if self.bad_tool else "ticket_status"
            )
        if "客服意图分析专家" in prompt:
            message = prompt.split('用户消息: "')[-1].split('"')[0]
            category = "query"
            if "退款" in message:
                category = "billing"
            elif "改" in message:
                category = "request"
            elif "投诉" in message or "签收" in message:
                category = "complaint"
            return text_output(json.dumps({"intent": category, "confidence": 0.98}))
        if "搜索子查询" in prompt:
            # Force > 3 candidates on at least one request to exercise reranking.
            return text_output(
                '["密码重置","应用崩溃","退款","配送说明"]' if "普通快递" in prompt else "[]"
            )
        if "按相关性打分" in prompt:
            rows = [line for line in prompt.splitlines() if re.match(r"^\d+\.", line)]
            order = sorted(range(len(rows)), key=lambda i: "配送说明" not in rows[i])
            return text_output(json.dumps(order))
        if "客服质量评估专家" in prompt:
            return text_output('{"relevance":1,"accuracy":1,"completeness":1,"helpfulness":1}')
        if "非敏感偏好" in prompt:
            return text_output('{"preferences":["中文"]}')
        if "请只回复 OK" in prompt:
            return text_output("OK")
        if "[证据核验]" in body.get("instructions", ""):
            return text_output(grounded_policy_reply(prompt, body["instructions"]))
        if "账单服务专家" in body.get("instructions", ""):
            return text_output("退款申请需要审核。")
        question = prompt.split("当前问题\n")[-1]
        for word, reply in [
            ("海外", "没有匹配的配送政策。"),
            ("普通快递", "标准配送需 3-5 个工作日。"),
            ("轨迹", "发货后通常在 24 小时内更新。"),
            ("收货地址", "发货前请联系客服。"),
            ("已经发出", "建议转人工核实能否更改地址。"),
            ("签收", "请先核实是否有他人代收。"),
            ("没到", "可凭订单号联系客服查件。"),
            ("没收到", "请联系人工客服查件。"),
        ]:
            if word in question:
                return text_output(reply)
        return text_output("不能直接查实时轨迹，请准备订单号或运单号。")


@contextmanager
def gateway():
    stub = Gateway()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.calls.append((self.path, self.headers, body))
            if stub.fail:
                self.send_error(503, "private upstream details")
                return
            response = {"status": "completed", "output": stub.reply(body)}
            event = json.dumps({"type": "response.completed", "response": response})
            data = (
                'data: {"type":"response.created"}\n\n'
                + f"event: response.completed\ndata: {event}\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        stub.url = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            yield stub
        finally:
            server.shutdown()
            thread.join(timeout=3)
