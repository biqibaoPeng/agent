"""Render an acknowledgement only after the caller has committed a support ticket."""

from core.shipping import SHIPPING_TOPIC
from tools.tickets import TicketRegistration


def ticket_receipt(answer: str, subject: str, ticket: TicketRegistration) -> str:
    states = {"open": "待人工受理", "in_progress": "人工处理中"}
    if not ticket.ticket_id or ticket.status not in states:
        raise ValueError("A committed active ticket is required")
    action = "已登记人工处理工单" if ticket.created else "本次会话已有人工处理工单，未重复提交"
    lines = [
        answer,
        f"{action}，当前状态为{states[ticket.status]}。目前还没有接通实时坐席。",
        f"工单号 {ticket.ticket_id}。请保留编号，用当前账号发送“查询工单”加上该编号查看进度。",
    ]
    if SHIPPING_TOPIC.search(subject):
        lines.append(
            "抱歉让您久等了。等待人工处理期间，您可以先在订单详情查看包裹的最新物流状态和更新时间。"
            "如果显示签收但没有收到，请先核对代收点或家人是否代收。"
            "请备好订单号或运单号，方便客服核实。无需在此发送完整住址或支付信息。"
        )
    return "\n".join(lines)
