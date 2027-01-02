"""Render an acknowledgement only after the caller has committed a support ticket."""

import re
import unicodedata

from echomind.support.shipping import SHIPPING_TOPIC
from echomind.support.tickets import TicketRegistration

# The service can open a ticket, but cannot arrange a call or email on the
# user's behalf. A request for a particular channel never implies consent to
# substitute a ticket. Keep this constraint at dispatch, independent of the
# active intent model or a preclassified Request.
_ROLE = (
    r"\b(?:agent|human|person|operator|supervisor|representative|executive|manager|"
    r"someone|somebody|assistant|customer (?:support|care|service))s?\b"
)
_CN_ROLE = r"(?:客服主管|客服专员|专员|真人|人工|坐席|经理|客服)(?:客服|坐席|服务)?"
_CHANNEL = re.compile(
    rf"{_ROLE}(?:'s)? (?:contact (?:information|details)|telephone|phone|mobile|"
    r"e-?mail|whatsapp|number|extension|office address)\b|"
    rf"\b(?:phone number|contact details|e-?mail address|number|extension) (?:for|of) "
    rf"(?:(?:a|an|the|real|live|my|your|support|human|service|customer) ){{0,5}}{_ROLE}|"
    rf"{_ROLE}(?: please| right now| directly)? (?:by|on|via|over|through|using|per) (?:the |a )?"
    r"(?:e-?mail|phone|telephone|whatsapp|text(?: message)?|sms)\b|"
    rf"{_ROLE}(?: to| please)? (?:call me|phone me|e-?mail me|give me a call|text me)\b|"
    rf"{_CN_ROLE}的?"
    r"(?:联系方式|邮箱|邮件地址|电话号码|电话|手机号|微信号|分机号)|"
    rf"{_CN_ROLE}(?:尽快|请|给我|帮我){{0,3}}"
    r"(?:回个?电(?:话)?|打个?电话|发邮件|发短信|加我微信|(?:用|通过)?(?:微信|电话|短信)联系我)|"
    r"(?:通过|用|拨打|发)(?:打)?(?:电话|微信|邮件|短信|邮箱).{0,14}"
    r"(?:联系|找到?|请教|咨询|接通|转接?)(?:一下|一位)?(?:客服|人工|真人|坐席|经理)"
)
_REPORT = re.compile(
    r"(?:电话|号码|邮箱)(?:一直|总是|根本|都|老是)?"
    r"(?:打不通|没人接|无人接听|无效|有误|不可用|被停用|无法接通)|"
    r"\b(?:spoke|talked|contacted|was told|was given)\b"
)


def channel_request(message: str) -> bool:
    """Recognize unsupported contact channels, preserving email as an issue topic."""
    text = " ".join(unicodedata.normalize("NFKC", message).casefold().replace("’", "'").split())
    # Do not turn a report of a failed call or past contact into a new inquiry.
    for clause in re.split(r"[。！？!?;；,，]", text):
        match = _CHANNEL.search(clause)
        if not match:
            continue
        if _REPORT.search(clause) and not re.search(
            r"\b(?:need|want|would like|connect|transfer|talk|speak)\b|请转|我要找", clause
        ):
            continue
        return True
    return False


def handoff_guidance(message: str) -> str:
    """Describe the supported workflow without asserting an action or service SLA."""
    if not re.search(r"[\u4e00-\u9fff]", message):
        return (
            'No ticket was created for this question. Reply "human agent" to request a support '
            "ticket. This does not connect a live agent. You can check the ticket using the "
            "command on the receipt. For contact details, hours, fees or waiting times, "
            "please check the official support channel."
        )
    return (
        "本次咨询未创建工单。需要人工跟进时，请单独回复“转人工”。"
        "系统会登记工单，同一会话已有待受理或处理中的工单时会返回原工单号，无法直接接通实时坐席。"
        "收到回执后，用当前账号发送回执里的查询指令就能查看进度。"
        "联系方式、在线时间、收费和等待时长请以平台官方客服渠道为准。"
    )


def ticket_command(ticket_id: str) -> str:
    """Exact instruction shared by the receipt and its authenticated reader."""
    return f"查询工单 {ticket_id}"


def ticket_receipt(answer: str, subject: str, ticket: TicketRegistration) -> str:
    states = {"open": "待人工受理", "in_progress": "人工处理中"}
    if not ticket.ticket_id or ticket.status not in states:
        raise ValueError("A committed active ticket is required")
    action = "已登记人工处理工单" if ticket.created else "本次会话已有人工处理工单，未重复提交"
    shipping = bool(SHIPPING_TOPIC.search(subject))
    lines = [
        ("抱歉让您为包裹的事费心了。" if shipping else "") + answer,
        f"{action}，当前状态为{states[ticket.status]}。目前还没有接通实时坐席。",
        "请保留工单号。用当前账号复制并发送下面这一行，就能查看处理进度：",
        ticket_command(ticket.ticket_id),
    ]
    if shipping:
        lines.append(
            "如果现在就需要和人工沟通，请通过平台官方客服渠道提供上面的工单号，询问能否直接接入坐席。"
            "建议备好订单号或运单号、最近一条物流状态和更新时间，方便客服核实。"
            "无需在此发送完整住址或支付信息。"
        )
    return "\n".join(lines)
