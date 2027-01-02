"""Minimize customer history in model calls and mask explicit credential values."""

import re
import unicodedata

from echomind.intent.patterns import follow_up_context
from echomind.lexicon import required_operations
from echomind.support.shipping import (
    ADDRESS_CHANGE,
    refund_during_delay,
    shipping_guide,
    tracking_followup,
)

# Explicit labels avoid treating every business identifier or error code as a secret.
_EMAIL = re.compile(r"[a-zA-Z0-9._%+-]{1,64}@[a-zA-Z0-9.-]{1,190}\.[a-zA-Z]{2,24}")
_VALUE = re.compile(
    r"(?P<label>密码|口令|验证码|动态码|密钥|访问令牌|身份证号?|银行卡号?|"
    r"\b(?:password|passcode|otp|secret|api[ _-]?key|access[ _-]?token)\b)"
    r"(?P<separator>[ \t]*(?:是|为|[:=：]|\bis\b)[ \t]*|[ \t]+(?=[^\s]{0,48}\d)|(?=\d{4}))"
    r"(?!\[已隐藏\])(?=[A-Za-z0-9_~.!@#$%^&*+\-/]{4})[!-~]+",
    re.I,
)
_AUTH = re.compile(r"(?i)\bbearer[ \t]+[a-z0-9._~+/=-]{6,}")
_PHONE = re.compile(
    r"(?P<label>联系电话|手机号码?|电话号码|电话|联系号码|\b(?:phone|mobile)\b)"
    r"(?P<separator>[ \t]*(?:是|为|[:=：])?[ \t]*)"
    r"\+?(?:\d[ \t-]?){6,17}\d(?!\d)",
    re.I,
)
_FOLLOW = re.compile(
    r"^(?:还有呢|能详细说说吗|接着说|继续|具体呢|接下来呢)[？?。!！]*$"
    r"|^(?:怎么|为什么)?还(?:查不到|看不到|没更新).{0,8}(?:物流|包裹|轨迹|快递)"
    r"|^(?:and then|what about|how long|what next)\b",
    re.I,
)
# A bare follow-up alone should not disclose the user's last unrelated note.
_TOPIC = re.compile(
    r"退款|退费|退钱|售后|退货|换货|订单|配送|快递|物流|运单号?|发货|包裹|签收|查件|轨迹|邮费|"
    r"改址|更改地址|改地址|改收货地址|收货地址|收货|运费|支付|发票|扣款|账单|付款|会员|积分|"
    r"登录|登陆|密码|验证码?|账号|账户|报错|故障|错误|崩溃|闪退|网络|缓存|加载|网页|应用|软件|客户端|"
    r"\b(?:refund|order|tracking|delivery|shipment|account|login|payment|invoice|error)\b",
    re.I,
)
# Avoid copying an entire otherwise relevant sentence containing a name, note,
# address or identifier. Only these business terms cross the turn boundary.
_TERMS = re.compile(
    _TOPIC.pattern
    + r"|提交|查询|申请|审核|进度|到账|原路|状态|重复|扣费|质量|退款记录|条件|有效期|兑换|等级|"
    r"标准|加急|同城|偏远|时效|费用|运费|延误|延迟|未收到|没收到|未送达|没到|没更新|"
    r"还没发货|已发货|未发货|查|到哪|位置|寄回|重置|修改|绑定|失败|卡顿|慢|"
    r"(?<![0-9A-Za-z-])(?:401|500)(?![0-9A-Za-z-])",
    re.I,
)


# Preserve order, negation and temporal links in short ordinary questions.
# Tokenize once, without a repeated alternation with overlapping prefixes.
_SENTENCE = re.compile(
    _TERMS.pattern
    + r"|请问|我想|了解|已经|还没|一直|需要|提供|设置|准备|遇到|时|怎么|如何|多少|多久|"
    r"什么时候|几天|能否|可以|无法|不能|成功|通过|没有|不是|是不是|之后|之前|"
    r"前|后|我|吗|呢|是|的|了|能|[ ，,。！？!?]",
    re.I,
)


def redact(text: str) -> str:
    """Handle common labelled values. Free-form personal information may remain."""

    def mask(value):
        value = _AUTH.sub("Bearer [已隐藏]", value)
        for rule in (_VALUE, _PHONE):
            value = rule.sub(r"\g<label>\g<separator>[已隐藏]", value)
        return _EMAIL.sub("[邮箱已隐藏]", value)

    # Avoid normalizing arbitrary business identifiers on unrelated inputs.
    result = mask(text)
    normalized = unicodedata.normalize("NFKC", result)
    if normalized != result:
        checked = mask(normalized)
        if normalized != checked:
            return checked
    return result


def scoped_history(question: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Resolve a continuation using only the preceding relevant user topic."""
    if not history:
        return []
    previous = next((t["content"] for t in reversed(history[-3:]) if t["role"] == "user"), "")
    if not previous:
        return []
    carry = (
        follow_up_context(question, history)
        or _FOLLOW.search(question.strip())
        or tracking_followup(question, history)
        or shipping_guide(question, history) != shipping_guide(question, [])
        or (refund_during_delay(question, history) and not refund_during_delay(question, []))
    )
    if not carry:
        return []
    previous = unicodedata.normalize("NFKC", redact(previous))
    if not (_TOPIC.search(previous) or ADDRESS_CHANGE.search(previous)):
        return []
    if len(previous) <= 80 and not _SENTENCE.sub("", previous):
        return [{"role": "user", "content": previous}]
    terms = []
    if ADDRESS_CHANGE.search(previous):
        terms.append("改收货地址")
    terms.extend(group[0] for group in required_operations(previous))
    terms.extend(_TERMS.findall(previous))
    # Keep the order and avoid generating spurious phrases across sentences.
    topic = " ".join(dict.fromkeys(terms))[:180]
    return [{"role": "user", "content": topic}] if topic else []


def display_preferences(profile: dict) -> list[str]:
    """Only fixed presentation preferences can be mixed with a new topic."""
    if not isinstance(profile, dict):
        return []
    values = profile.get("preferences")
    if not isinstance(values, list):
        return []
    allowed = {"中文", "简体中文", "繁體中文", "英文", "英语", "简洁", "详细", "分点说明"}
    return [v for v in values[:5] if isinstance(v, str) and v in allowed]
