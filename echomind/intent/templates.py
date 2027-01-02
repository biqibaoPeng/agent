"""Few-shot examples used by both model prompts and local character embeddings."""

from typing import Dict, List

from echomind.intent.models import IntentCategory

# ── Few-shot 模板（同时用于 LLM 示例和 Embedding 匹配）────────────────────────
_TEMPLATES: Dict[IntentCategory, List[str]] = {
    # Keep Chinese examples first for the existing Chinese prompt. English examples
    # make the local retrieval and embedding fallback useful across supported locales.
    IntentCategory.QUERY: [
        "我的订单状态是什么？",
        "快递什么时候到？",
        "Where is my order?",
        "What products do you recommend?",
        "Is this item available?",
    ],
    IntentCategory.COMPLAINT: [
        "等了好几个小时！",
        "服务太差了！",
        "一直没人处理！",
        "我要投诉！",
        "My package is late.",
        "The service was terrible.",
    ],
    IntentCategory.REQUEST: [
        "帮我取消订单",
        "我需要修改地址",
        "Cancel my order.",
        "Change my delivery address.",
        "Notify me when it is back in stock.",
    ],
    IntentCategory.GREETING: ["你好", "嗨，有人吗", "早上好", "Hello, is anyone there?"],
    IntentCategory.ESCALATION: [
        "转人工客服",
        "找你们经理",
        "I want to speak with a human agent.",
    ],
    IntentCategory.TECHNICAL: [
        "应用一直崩溃",
        "无法登录",
        "出现500错误",
        "The app keeps crashing.",
        "The login page is not working.",
    ],
    IntentCategory.BILLING: [
        "为什么扣了两次款？",
        "申请退款",
        "发票问题",
        "请协助退款",
        "I need a refund.",
        "I want to return my order.",
        "Why was my card charged?",
    ],
    IntentCategory.ACCOUNT: [
        "修改邮箱",
        "注销账户",
        "更新个人信息",
        "如何重置密码？",
        "I forgot my password.",
        "Someone accessed my account.",
    ],
    IntentCategory.FEEDBACK: [
        "服务很棒！",
        "非常满意",
        "给个好评",
        "Thank you, the support was great.",
    ],
}
