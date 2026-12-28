"""Render an acknowledgement only after the caller has committed a support ticket."""

import re

from core.shipping import SHIPPING_TOPIC
from tools.tickets import TicketRegistration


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
