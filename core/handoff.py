"""Render an acknowledgement only after the caller has committed a support ticket."""

from core.shipping import SHIPPING_TOPIC


def ticket_receipt(answer: str, subject: str, ticket_id: str) -> str:
    if not ticket_id:
        raise ValueError("A committed ticket is required")
    lines = [
        answer,
        f"人工处理工单号 {ticket_id}。可发送“查询工单”加上该编号查看进度。",
        "工单已登记，目前还没有接通实时坐席。",
    ]
    if SHIPPING_TOPIC.search(subject):
        lines.append(
            "理解您对包裹的担心。请保留订单号或运单号、最近一条物流状态和更新时间，"
            "方便客服核实。无需在此发送完整住址或支付信息。"
        )
    return "\n".join(lines)
