"""Policy selection for the existing general agent. No carrier or order access."""

import re
import unicodedata
from dataclasses import dataclass

from echomind.evidence import Decision
from echomind.lexicon import RETURN_POSTAGE, knowledge_requirements, required_operations

# Codes may include "401". Only remove explicitly labelled identifiers for routing.
TRACKING_NUMBER = re.compile(
    r"(?:运单号|快递单号|物流单号|订单号)\s*(?:为|是|[:：#])?\s*"
    r"(?=[a-zA-Z0-9-]{5,64}(?![a-zA-Z0-9-]))(?=[a-zA-Z0-9-]*\d)[a-zA-Z0-9-]+"
)
ADDRESS_CHANGE = re.compile(
    r"(?:改|换|变更|更新)(?:一下|下|个)?(?:收货|配送|送货)?地址|改址"
    r"|(?:收货|送货|配送)地址(?:填|写|选)?错"
    r"|(?:收货|送货|配送)地址(?:改成|换成|变更为|更新为|修改为|改为)"
)
SIGNATURE_DISPUTE = re.compile(
    r"签收.{0,15}(?:(?:没|未)(?:有)?(?:收到(?!退款|退费|返款)|拿到|收货|收件|取到)|并非本人|不是本人)|签收异常|冒签"
)
_SHIPPED = re.compile(r"(?:已经|已|刚刚|刚)(?:发货|发出|寄出)|(?:发货|发出|寄出)了")
SHIPPING_TOPIC = re.compile(
    r"物流|快递|包裹|运单|配送|寄送|发货|轨迹|查件|签收|送达|运费|邮费|邮寄|寄到|寄往|送货|收货地址"
)
_DELAY = re.compile(
    r"没到|未到|没收到|未收到|没送到|未送达|延迟|超时|逾期|延误|丢件|查件|迟迟|没(?:有)?动静|停滞|卡住"
)
_TIMING = re.compile(r"多久|几天|何时|什么时候|多长时间|运费|邮费|快递费|费用|多少钱|当天|时效")
_BILLING = re.compile(r"退款|退货|退钱|退费|账单|扣款|发票|支付|订阅|refund", re.I)
_CLAIM = re.compile(r"理赔|赔偿|赔付|补偿|违约金|保价")
_RULE = re.compile(r"政策|规则|条件|标准|金额|比例|上限|下限|范围|期限|收取|计算|多少|几天|怎么算")
_PAYMENT_DELAY = re.compile(
    r"(?:退款|退费|钱|款项|退钱|运费|邮费).{0,8}(?:到账|退回|入账|没到|未到|没收到|未收到)"
    r"|(?:没|未)(?:有)?收到(?:退款|钱|款项|运费|邮费)"
)
_TRACKING_UPDATE = re.compile(
    r"更新|轨迹|看不到物流|(?:查到|看到|看见|查看|刷新)(?:物流|运单|快递信息)"
    r"|(?:物流|运单)[^，,。！？?!；;\n]{0,8}(?:刷新|显示出来|看见|查到|看到)"
)
_BARE_TRACKING = re.compile(r"[A-Za-z]{1,4}[0-9]{6,22}|[0-9]{8,22}")

# Receipts bypass generation. Without one, a generated completion claim is unsafe.
_ADDRESS_RECEIPT = re.compile(
    r"已(?:经)?(?:成功)?(?:(?:为|替|给|帮)您)?(?:将|把)?(?:您(?:的)?)?"
    r"(?:订单的?)?(?:(?:配送|收货|送货)?地址)?(?:完成)?(?:修改|更改|变更|改址|改为|改成|改好|更新)"
    r"|(?:改址|修改|更改|更新|变更)(?:已)?(?:成功|完成|好了)"
    r"|(?:收货|配送|送货)?地址(?:现)?已?(?:改成|改为|改好了)"
)
_UNCERTAIN = re.compile(
    r"(?:无法|不能|没法|不)(?:保证|承诺|确保|确认|确定)"
    r"(?:您(?:的)?)?(?:收货地址|地址|改址)?(?:一定|能够|可以|能|会)?$"
)


def personal_shipping_request(message: str) -> bool:
    """Conservative cost-routing guard, independent of the intent classifier."""
    text = unicodedata.normalize("NFKC", message)
    return any(
        pattern.search(text)
        for pattern in (TRACKING_NUMBER, _BARE_TRACKING, ADDRESS_CHANGE, SIGNATURE_DISPUTE)
    )


def unverified_address_claim(answer: str) -> bool:
    """Conservatively screen generated address advice, never authoritative tool receipts."""
    text = re.sub(r"[\s*_]+", "", unicodedata.normalize("NFKC", answer))
    for match in _ADDRESS_RECEIPT.finditer(text):
        if not _UNCERTAIN.search(text[max(0, match.start() - 24) : match.start()]):
            return True
    return False


def _billing_clause(text: str) -> bool:
    return bool(_BILLING.search(text) or RETURN_POSTAGE.search(text))


def _previous_user(history: list[dict] | None) -> str:
    return next((m["content"] for m in reversed((history or [])[-3:]) if m["role"] == "user"), "")


def refund_during_delay(message: str, history: list[dict] | None) -> bool:
    """A delay does not establish eligibility or the order of a refund and a return."""
    if (
        not re.search(r"退款|退钱|退费|refund", message, re.I)
        or _PAYMENT_DELAY.search(message)
        or RETURN_POSTAGE.search(message)
        or re.search(r"审核时间|审核多久|退款记录|退款进度|会员|订阅|发票|重复扣款", message)
    ):
        return False
    return any(
        not _PAYMENT_DELAY.search(text)
        and (
            (SHIPPING_TOPIC.search(text) and _DELAY.search(text))
            or re.search(r"(?:没|未)(?:有)?收(?:到)?货|货(?:还|一直)?没到", text)
        )
        for text in (message, _previous_user(history))
    )


def claim_policy_question(message: str) -> bool:
    """Policy amounts and conditions require evidence even when a delay suggests tracing."""
    return bool(_CLAIM.search(message) and _RULE.search(message))


RETURN_RULE_TASK = (
    "\n本轮把申请条件、实际退款顺序和个人资格分开处理。核验以下子问题："
    "一般可在什么时间和条件下申请退款？超出这一期限有何要求？已经发货时退货与退款如何排序？"
    "如有明确规定，按上面的 JSON 格式回答，分别复制同一份政策中与这些条件有关的完整原句，"
    "每个引文只放一句，最多三条。保留发货前提、适用时间和例外，不要引用审核或到账时长。"
    "不要判断本人能否先行申请。资料不足或互相矛盾时仍按上面的不足格式输出。"
)


def delayed_refund_reply(result: Decision) -> Decision:
    """Show a complete, sourced condition, never a generated authorization to issue a refund."""
    if result.event == "evidence_invalid":
        return result
    note = "提交申请和实际退款是两步。仅凭未收到货，现有资料不足以确认您能否提前申请。"
    next_step = (
        "请先在订单详情核对购买时间和是否已发货。若仍在运输中，"
        "可凭订单号联系官方客服查件，确认未收货时能否先提交售后申请。"
        "您购买几天了，订单现在显示什么状态？只需说明天数和状态，请勿发送支付凭证或完整地址。"
    )
    insufficient = Decision(note + next_step, [], "evidence_insufficient")
    if len(result.sources) != 1:
        return insufficient
    sentences = {s.strip() for s in re.split(r"[。！？\n]", result.sources[0]["content"])}
    requirements, shipped = [], []
    for item in dict.fromkeys(result.quotes):
        clause = item.strip("。 ")
        if clause not in sentences or len(clause) > 160 or "退款" not in clause:
            return insufficient
        if re.search(r"已(?:经)?发货", clause) and "退货" in clause:
            shipped.append(clause)
        elif re.search(r"无理由|质量问题|购买后|下单后", clause):
            requirements.append(clause)
        else:
            return insufficient
    if len(shipped) != 1:
        return insufficient
    rules = "\n".join(f"• {clause}。" for clause in requirements + shipped)
    return Decision(
        f"{note}\n{rules}\n{next_step}",
        result.sources,
        "evidence_supported",
        result.quotes,
    )


def tracking_followup(message: str, history: list[dict] | None) -> bool:
    if not _BARE_TRACKING.fullmatch(message):
        return False
    previous = _previous_user(history)
    return bool(
        SHIPPING_TOPIC.search(previous) and re.search(r"查|到哪|位置|轨迹|进度|运单号", previous)
    )


@dataclass(frozen=True)
class ShippingGuide:
    # Only the retrieved sentence supplies times, prices or policy conditions.
    keyword: str
    advice: str = ""

    def demo_reply(self, documents: list[dict]) -> str:
        for doc in documents:
            for sentence in re.split(r"(?<=。)|\n", doc["content"]):
                if self.keyword in sentence:
                    return f"根据《{doc['title']}》\n{sentence.strip()}\n{self.advice}".strip()
        return self.advice or "暂时没有匹配的配送规则，请向客服核实。"


def _address_followup(message: str, history: list[dict] | None) -> bool:
    """Carry over only the immediately preceding address question and a dispatch update."""
    if not re.fullmatch(
        r"(?:那|但|可是|但是)?(?:订单|包裹|快递)?(?:已经|已|刚刚|刚|还没|尚未|未)?"
        r"(?:发货|发出|寄出)了?(?:[，,]?怎么办)?[呢啊？?。！!]*",
        message,
    ):
        return False
    return bool(ADDRESS_CHANGE.search(_previous_user(history)))


def missing_delivery_policy(message: str) -> str | None:
    """Keep the Skill's next step on a confirmed gap without inventing delivery terms."""
    if not SHIPPING_TOPIC.search(message):
        return None
    if not any(group[0] == "海外" for group in knowledge_requirements(message)):
        return None
    return (
        "现有资料中没有匹配的海外配送政策，无法确认能否寄到目的地。"
        "下单前可先查看商品说明中的配送范围，或向官方客服提供商品名称和目的国家或地区，"
        "核实是否可送达、运费和预计时效。无需提供完整收货地址。"
    )


def shipping_guide(message: str, history: list[dict] | None) -> ShippingGuide | None:
    if required_operations(message):
        return None
    shipped = bool(_SHIPPED.search(message))
    if ADDRESS_CHANGE.search(message) or _address_followup(message, history):
        advice = "请先确认订单是否已发货。"
        if shipped:
            advice = "发货后请联系人工客服核实能否改址，无法保证更改成功。"
        elif re.search(r"(?:没|未)发货", message):
            advice = "请尽快联系客服核实修改，当前对话不能直接更改地址。"
        return ShippingGuide("收货地址", advice)
    if SIGNATURE_DISPUTE.search(message):
        return ShippingGuide(
            "订单显示异常",
            "请先核实家人、前台或代收点是否代收。若仍未找到，请凭订单号或运单号联系人工客服查件。",
        )
    supplied_code = tracking_followup(message, history)
    if not supplied_code and not SHIPPING_TOPIC.search(message):
        return None

    # "已发货还能退货吗" has one billing need. A delayed parcel or an independent
    # delivery question alongside a refund calls for both agents.
    mixed = _billing_clause(message)
    if mixed:
        parts = re.split(r"[，,。！？?!；;\n]|另外|同时|以及", message)
        delivery = " ".join(p for p in parts if SHIPPING_TOPIC.search(p) and not _billing_clause(p))
        if not delivery and not re.search(
            r"(物流|包裹|快递|配送).{0,5}(还没到|未送达|延误|查件|到哪|没收到|没更新)", message
        ):
            return None
        message = delivery or message
    number = supplied_code or TRACKING_NUMBER.search(message)
    reference = "已有编号" if number else "订单号或运单号"
    if re.search(
        r"发货时间|(?:何时|多久|什么时候|几天|几点)(?:能|才)?发货|(?:还没|尚未|未)发货", message
    ):
        return ShippingGuide("发货时间", "暂时无法确认具体发货时间，请凭订单号向客服核实。")
    if re.search(r"节假日|配送时间|几点", message):
        return ShippingGuide("配送时间")
    if _DELAY.search(message):
        return ShippingGuide(
            "查件", f"抱歉让您久等了。请准备{reference}和收货地区，联系人工客服核实配送进度。"
        )
    # Time to first tracking event and time to delivery are different policies.
    if _TRACKING_UPDATE.search(message):
        return ShippingGuide("物流信息", "当前无法查看实时轨迹，请以承运商的官方记录为准。")
    if _TIMING.search(message) or re.search(r"(?:标准|同城|加急)配送", message):
        if "偏远" in message:
            return ShippingGuide("偏远地区")
        if "加急" in message:
            return ShippingGuide("加急配送")
        if "同城" in message:
            return ShippingGuide("同城配送")
        return ShippingGuide("标准配送")
    if (
        number
        or re.search(r"查|进度|到哪|在哪|单号|状态|位置", message)
        or (not mixed and ("我的" in message or shipped))
    ):
        return ShippingGuide(
            "物流信息",
            f"当前无法查询实时轨迹，请凭{reference}在承运商官方渠道查询或联系人工客服核实。",
        )
    return None
