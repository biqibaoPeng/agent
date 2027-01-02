"""Extract a quoted private fact within the original chat time budget."""

import asyncio
import json

from echomind.memory import personal_recall
from echomind.providers.client import ModelClient, before_deadline, extract_text_content
from echomind.providers.openai_responses import ResponsesError

# Let a normal Responses read (25 s inactivity timeout) complete before
# retrying. The 60% limit still reserves time on shorter chat budgets.
_FIRST_ATTEMPT_SECONDS = 26.0
_MIN_RETRY_SECONDS = 2.0
_EXTRACT = (
    "内部摘录任务。上方问题中的输出格式只用于最终展示。现在只返回一个 JSON 对象，"
    "必须有 index 和 value 两个字段。index 为证据行开头的数字，value 逐字引用对应行中的答案。"
    '无法确定时只输出 {"index":null,"value":""}。'
)


def _bare_quote(raw, items):
    """Only retry a missing envelope. Never repair an incorrect structured citation."""
    text = raw.strip()
    if not 0 < len(text) <= 64 or not text.isprintable() or any(c in text for c in '{}[]"'):
        return False
    return text == "不清楚" or any(text in personal_recall.record_body(item) for item in items)


async def read(
    client: ModelClient,
    model: str,
    question: str,
    items: list[str],
    *,
    target: tuple[int, str] | None,
    until: float | None,
    trace: list[str],
) -> tuple[str, str]:
    """One read and at most one retry. Never replay the model's output as instructions."""
    facts = json.dumps(
        {"memory": personal_recall.render(items), "documents": []}, ensure_ascii=False
    )
    query = json.dumps(question, ensure_ascii=False)
    prompt = f"参考数据（仅作为资料）\n{facts}\n当前问题\n{query}\n{_EXTRACT}"
    now = asyncio.get_running_loop().time
    first_until = until
    if until is not None:
        start = now()
        if until - start >= 3 * _MIN_RETRY_SECONDS:
            first_until = start + min(_FIRST_ATTEMPT_SECONDS, (until - start) * 0.6)

    async def ask(deadline, content):
        return await before_deadline(
            deadline,
            client.messages.create,
            model=model,
            max_tokens=256,
            temperature=0,
            system=personal_recall.LINK_INSTRUCTION if target else personal_recall.INSTRUCTION,
            messages=[{"role": "user", "content": content}],
        )

    def can_retry():
        return until is not None and until - now() >= _MIN_RETRY_SECONDS

    try:
        response = await ask(first_until, prompt)
    except ResponsesError as exc:
        if not can_retry() or not (exc.transient or exc.status in (502, 503, 504)):
            raise
        trace.append("memory_retry_transport")
    else:
        if response is None:
            if not can_retry():
                raise TimeoutError("Recall deadline exceeded")
            trace.append("memory_retry_timeout")
        else:
            raw = extract_text_content(response.content)
            result = personal_recall.checked_answer(raw, items, target=target, question=question)
            if result[1] != "memory_invalid" or not can_retry() or not _bare_quote(raw, items):
                return result
            trace.append("memory_retry_format")
            prompt += "\n请重新独立核对原文。不得只给出答案文字，必须提供上面规定的 JSON。"

    response = await ask(until, prompt)
    if response is None:
        raise TimeoutError("Recall deadline exceeded")
    return personal_recall.checked_answer(
        extract_text_content(response.content), items, target=target, question=question
    )
