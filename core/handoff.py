"""Render an acknowledgement only after the caller has committed a support ticket."""

from core.shipping import SHIPPING_TOPIC
from tools.tickets import TicketRegistration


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
