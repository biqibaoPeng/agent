"""Ticket recognition, consent boundaries, urgency and deterministic classification."""

import re
from typing import Any, Dict

from echomind.intent.boundaries import explicit_handoff_cn, handoff_inquiry
from echomind.intent.models import IntentCategory, UrgencyLevel
from echomind.support.shipping import (
    ADDRESS_CHANGE,
    SHIPPING_TOPIC,
    SIGNATURE_DISPUTE,
    TRACKING_NUMBER,
)

# 紧急关键词
_URGENCY_KEYWORDS = {
    UrgencyLevel.CRITICAL: ["紧急", "emergency", "urgent", "asap", "立刻"],
    UrgencyLevel.HIGH: ["今天", "马上", "尽快", "hurry", "now"],
    UrgencyLevel.MEDIUM: ["这周", "soon", "快点"],
}

# Ticket numbers should not participate in keyword routing (some contain '401').
TICKET_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
_NEGATED = re.compile(
    r"(?:不需要|不想|不用|无需|别|不要|不必|不|取消|暂缓)\s*(?:(?:再|你|您|急着|帮我|给我|替我|直接|联系|接通|接|找|转接)\s*){0,3}"
    r"(?:(?:转接?(?:到)?|对接|联系|接通|找)?(?:一下|一个|个|一位)?(?:人工|真人)(?:客服|服务)?|找经理|"
    r"(?:创建|提交|开|登记)(?:一个|一张)?(?:人工)?工单|紧急|立刻)"
    r"|\bnot\s+(?:urgent|an emergency)\b",
    re.IGNORECASE,
)


# Requests to a human need explicit consent. Merely mentioning an agent is insufficient.
_HUMAN = (
    r"(?:a |an |the |your )?(?:(?:human|live|real|support|customer (?:service|care)) )?"
    r"(?:agent|representative|person|supervisor|human|manager)"
)
_HANDOFF_REQUEST = re.compile(
    rf"(?:^|[,.!?]\s*)(?:(?:hi|hey|hello|please)\s+)*"
    rf"(?:(?:i (?:want|need|would like) to |i['’]d like to |need to |can i |could i |let me )?"
    rf"(?:speak|talk|chat) (?:to|with) |(?:(?:could|can) you )?(?:(?:transfer|connect) me (?:to|with)|put me through to) "
    rf"|i (?:want|need|would like) |i['’]d like ){_HUMAN}\b"
    r"|^(?:human agent|live agent|supervisor)(?: please)?[.!?]*$",
    re.IGNORECASE,
)
_DECLINED_EN = re.compile(
    r"\b(?:not|no|never|don['’]?t|without|avoid)\b[^,.!?\n]{0,72}"
    r"\b(?:agent|human|representative|supervisor|manager|transfer|real person|live chat|ticket)\b",
    re.IGNORECASE,
)

# Scores of 0.90 or more are reserved for business-specific, high-precision phrases.
# A single generic word such as 'available' is supporting evidence only.
_EN_RULES = [
    (cat, score, re.compile(rf"\b(?:{phrase})\b"))
    for cat, score, phrase in (
        (
            IntentCategory.ACCOUNT,
            0.94,
            r"account access|forgot (?:my )?password|sign[- ]?in|log[- ]?(?:in|into)|passwords?|"
            r"credentials|hack(?:ed|ing)?|fraud(?:ulent)?|security|suspicious|unauthorized|"
            r"not safe|someone else|protect my account",
        ),
        (
            IntentCategory.REQUEST,
            0.94,
            r"cancel(?:ing|ling|lation)?|abort|don['’]t ship|stop (?:the |my )?(?:order|shipment|process)|"
            r"(?:change|modify|update|edit) (?:my |the )?(?:shipping |delivery )?address|"
            r"(?:place|make) (?:a |an |my )?order|reschedule",
        ),
        (
            IntentCategory.COMPLAINT,
            0.94,
            r"late|delay(?:ed|s)?|still waiting|hasn['’]t arrived|not (?:here|received)|"
            r"behind schedule|overdue|(?:shipment|parcel|package|order) (?:is )?stuck|"
            r"lost (?:my |the )?(?:parcel|order|package)|slow this time",
        ),
        (
            IntentCategory.BILLING,
            0.94,
            r"refund(?:ed|s)?|money back|return(?:ing|s)?|send (?:it )?back|payments?|pay(?:ing)?|"
            r"(?:credit|debit) cards?|transactions?|billing|invoices?|checkout|charged|debited",
        ),
        (
            IntentCategory.REQUEST,
            0.91,
            r"restock(?:ed|ing)?|notify|alert(?:ed)?|let me know|email me|(?:back|return) in stock|"
            r"coming back|waiting for restock|when do you get more|when will you have",
        ),
        (
            IntentCategory.QUERY,
            0.91,
            r"track(?:ing)?|shipping update|delivery status|order (?:status|progress)|"
            r"where is my (?:box|stuff|order)|(?:check|status) (?:on |of )?(?:my |the )?(?:package|shipment|order)|courier",
        ),
        (IntentCategory.ACCOUNT, 0.85, r"accounts?|profile"),
        (
            IntentCategory.QUERY,
            0.85,
            r"items?|stock|availability|available|sold out|in store|pre[- ]order|"
            r"products?|recommend(?:ed|ations?)?|suggest(?:ions?)?|prices?|how much|"
            r"stores?|locations?|delivery time|shipping (?:fees?|cost)|for sale|buy this",
        ),
    )
]


def follow_up_context(message: str, history: list[dict[str, str]] | None) -> str:
    """Return the last user question only for a short, topic-free follow-up."""
    text = message.strip()
    if (
        not history
        or len(text) > 18
        or not re.search(
            r"^(那|它|然后|这个|还有|多久|什么时候|需要几天|要几天|几天|多长时间|大概|还要|怎么办)",
            text,
        )
    ):
        return ""
    if SHIPPING_TOPIC.search(text) or any(w in text for w in ("订单", "工单", "积分", "会员")):
        return ""
    return next((m["content"] for m in reversed(history[-3:]) if m.get("role") == "user"), "")


def declined_handoff(message: str) -> bool:
    return bool(_DECLINED_EN.search(message)) or any(
        any(word in m[0] for word in ("人工", "真人", "经理", "工单"))
        for m in _NEGATED.finditer(message)
    )


def pattern_recognize(message: str) -> Dict[str, Any]:
    """策略 3：关键词模式匹配（同步，零延迟兜底）。"""
    msg = _NEGATED.sub("", TICKET_ID.sub("", TRACKING_NUMBER.sub("单号", message.lower())))

    if handoff_inquiry(msg):
        return {"intent": IntentCategory.QUERY, "confidence": 0.94}
    if not declined_handoff(message):
        if _HANDOFF_REQUEST.search(msg.strip()):
            return {"intent": IntentCategory.ESCALATION, "confidence": 1.0}
        if explicit_handoff_cn(msg):
            return {"intent": IntentCategory.ESCALATION, "confidence": 0.85}
    if not re.search(r"[\u4e00-\u9fff]", msg):
        for category, score, rule in _EN_RULES:
            if rule.search(msg):
                return {"intent": category, "confidence": score}
    patterns = {
        IntentCategory.TECHNICAL: (
            "崩溃",
            "闪退",
            "卡顿",
            "报错",
            "错误",
            "白屏",
            "转圈",
            "空白页",
            "卡死",
            "加载失败",
            "无法登录",
            "登录失败",
            "打不开",
            "error",
            "crash",
            "401",
            "500错误",
        ),
        IntentCategory.BILLING: (
            "退钱",
            "退货",
            "退费",
            "退款",
            "扣款",
            "扣了",
            "发票",
            "付费",
            "账单",
            "订阅",
            "支付",
            "refund",
            "billing",
            "invoice",
            "return",
            "send back",
            "payment",
            "checkout",
        ),
        IntentCategory.ACCOUNT: (
            "口令",
            "密码",
            "邮箱",
            "账户",
            "账号",
            "锁定",
            "盗用",
            "盗号",
            "安全验证",
            "换绑",
            "password",
        ),
        IntentCategory.COMPLAINT: (
            "投诉",
            "太差",
            "糟糕",
            "horrible",
            "late order",
            "delivery delay",
            "still waiting",
            "hasn't shown",
            "taking more time",
            "等了很久",
            "不满意",
        ),
        IntentCategory.REQUEST: (
            "取消",
            "修改",
            "帮我",
            "预约",
            "提醒",
            "安排",
            "改成",
            "cancel",
            "abort",
            "restock",
            "back in stock",
        ),
        IntentCategory.FEEDBACK: (
            "满意",
            "很棒",
            "好评",
            "感谢",
            "谢谢",
            "表扬",
            "点赞",
            "真棒",
        ),
        IntentCategory.QUERY: (
            "工单",
            "订单",
            "单号",
            "积分",
            "会员",
            "自提点",
            "门店",
            "营业",
            "关门",
            "推荐",
            "商品",
            "产品",
            "status",
            "track",
            "tracking",
            "shipping update",
            "delivery status",
            "order progress",
            "stock",
            "available",
            "多久",
            "何时",
            "如何",
            "怎么",
        ),
    }
    if re.search(r"^(?:明白了|知道了|好的|好吧|不用了|没事|谢谢你)$|笑话|写首诗|天气|下雨", msg):
        return {"intent": IntentCategory.OTHER, "confidence": 0.95}
    if re.search(r"^(?:早|早上好|晚安|有人吗|在吗|在线吗)[！，。！？? ]*$", msg):
        return {"intent": IntentCategory.GREETING, "confidence": 0.95}
    shipping = SHIPPING_TOPIC.search(msg)
    # A duration or delivery quote is a question, not an instruction to act.
    needs_action = "需要" in msg and not (
        re.search(r"需要(?:多久|几天|多少天|多长时间)", msg)
        or (shipping and re.search(r"需要(?:几|多少|多长)", msg))
    )
    for category, keywords in patterns.items():
        if category == IntentCategory.COMPLAINT and SIGNATURE_DISPUTE.search(msg):
            return {"intent": category, "confidence": 0.85}
        if category == IntentCategory.REQUEST and (ADDRESS_CHANGE.search(msg) or needs_action):
            return {"intent": category, "confidence": 0.85}
        if category == IntentCategory.QUERY and shipping:
            return {"intent": category, "confidence": 0.85}
        if any(
            re.search(rf"\b{re.escape(word)}\b", msg) if word.isascii() else word in msg
            for word in keywords
        ):
            return {"intent": category, "confidence": 0.85}
    if msg.strip("！!。?？ ") in {
        "你好",
        "您好",
        "嗨",
        "hello",
        "hi",
        "hey",
        "早上好",
        "晚上好",
    }:
        return {"intent": IntentCategory.GREETING, "confidence": 0.95}
    return {"intent": IntentCategory.OTHER, "confidence": 0.0}


def urgency_level(message: str, intent: IntentCategory) -> UrgencyLevel:
    msg = _NEGATED.sub("", message.lower())
    for level, kws in _URGENCY_KEYWORDS.items():
        if any((re.search(r"\b" + kw + r"\b", msg) if kw.isascii() else kw in msg) for kw in kws):
            return level
    if intent == IntentCategory.ESCALATION:
        return UrgencyLevel.HIGH
    if intent == IntentCategory.COMPLAINT:
        return UrgencyLevel.MEDIUM
    return UrgencyLevel.LOW
