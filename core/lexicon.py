"""Small, auditable Chinese support glossary for the keyword branch of retrieval."""

import re

# Expand both sides. Keep the raw vector input unchanged so existing indexes remain valid.
_SYNONYMS = (
    ("退款", "退钱", "退费", "返款", "退款项", "refund"),
    ("运费", "邮费", "快递费", "邮资"),
    ("退货", "寄回", "退回商品"),
    ("质量", "瑕疵", "缺陷"),
    ("配送", "快递", "寄送", "送达", "送货"),
    ("账户", "账号", "帐号", "帐户"),
    ("密码", "口令", "password"),
    ("崩溃", "闪退", "死机", "crash"),
    ("登录", "登陆", "login"),
    ("加载慢", "卡顿", "加载太慢"),
    ("支付", "付款", "付钱"),
    ("积分", "积点"),
)
_STOP = {
    "可以",
    "请问",
    "提供",
    "收到",
    "什么",
    "怎么",
    "如何",
    "需要",
    "用户",
    "我的",
    "能否",
    "一直",
    "普通",
    "了解",
    "麻烦",
    "帮我",
    "确认",
    "知道",
    "说明",
    "相关",
    "规则",
    "详细",
    "说说",
    "一下",
    "问题",
    "吗",
    "呢",
}

# Shared nouns alone cannot substantiate a policy for a specific operation.
_OPERATIONS = (
    ("发票", "开票", "专票", "普票"),
    ("注销", "销户", "删除账号", "删除账户"),
    ("转让", "转赠", "赠送"),
    ("海外", "国际", "境外", "跨境"),
    ("保价", "保值"),
    ("货到付款", "到付"),
    ("补差价", "退差价", "价保", "保价退款"),
    ("挂失", "报失"),
    ("换货", "更换商品"),
)


def terms(text: str) -> set[str]:
    """The stable vocabulary used for ngram_v1 vectors."""
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower())
    tokens = set()
    for word in words:
        if word.isascii() or len(word) == 1:
            tokens.add(word)
        else:
            tokens.update(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def concepts(text: str) -> set[str]:
    """Canonical product vocabulary, distinct from incidental bigrams."""
    text = text.lower()
    return {group[0] for group in _SYNONYMS + _OPERATIONS if any(t in text for t in group)}


def lexical_terms(text: str) -> set[str]:
    text = text.lower()
    tokens = {t for t in terms(text) if len(t) > 1 or t.isascii()}
    tokens.update(concepts(text))
    return tokens - _STOP


def required_operations(query: str) -> list[tuple[str, ...]]:
    return [group for group in _OPERATIONS if any(term in query for term in group)]


def supports_operation(operations: list[tuple[str, ...]], source: str) -> bool:
    return not operations or any(term in source for group in operations for term in group)


def excerpt(question: str, content: str) -> str:
    """Pick source sentences verbatim, retaining the order of the original policy."""
    sentences = [s.strip() for s in re.split(r"(?<=[。！？])|\n", content) if s.strip()]
    if len(sentences) <= 3:
        return content
    query_tokens = lexical_terms(question)
    matched = [s for s in sentences if query_tokens & lexical_terms(s)]
    # Include surrounding conditions when a short question matches a policy heading only.
    if not matched or (len(matched) == 1 and matched[0] == sentences[0]):
        return content
    return "\n".join(matched[:5])
