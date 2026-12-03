import uuid
from datetime import datetime, timezone
from typing import Literal

from langchain_core.tools import tool
from sqlalchemy import and_, select

from app.core.security import PIIMasker, get_current_user_id
from app.db.database import get_db_session
from app.db.models import AfterSalesTicket, Order, User
from app.services.rules_engine import AfterSalesRulesEngine


@tool
def list_my_recent_orders() -> str:
    """查询当前登录用户最近的订单列表（收货地址已自动隐私脱敏）。"""
    user_id = get_current_user_id()
    with get_db_session() as db:
        orders = db.scalars(
            select(Order).where(Order.user_id == user_id).order_by(Order.created_at.desc()).limit(5)
        ).all()
        if not orders:
            return "您当前名下暂无订单记录。"
        lines = [
            f"- 订单号: {o.order_id} | 商品: {o.product_name} | 金额: ¥{o.amount} | 状态: {o.status} | 地址: {PIIMasker.mask_address(o.shipping_address)}"
            for o in orders
        ]
        return "您最近的订单如下：\n" + "\n".join(lines)


@tool
def query_order_detail(order_id: str) -> str:
    """根据订单号查询订单详情与物流状态。"""
    user_id = get_current_user_id()
    with get_db_session() as db:
        order = db.scalar(select(Order).where(and_(Order.order_id == order_id.strip(), Order.user_id == user_id)))
        if not order:
            return f"未查询到您名下的订单 {order_id}（请核对订单号是否正确）。"
        return (
            f"订单号: {order.order_id}\n"
            f"商品: {order.product_name} (品类: {order.category})\n"
            f"实付金额: ¥{order.amount}\n"
            f"订单状态: {order.status}\n"
            f"物流单号: {order.logistics_no or '暂无'} | 物流进度: {order.logistics_status or '待揽收'}\n"
            f"收货地址: {PIIMasker.mask_address(order.shipping_address)}"
        )


@tool
def create_after_sales_draft(
    order_id: str,
    ticket_type: Literal["REFUND_ONLY", "RETURN_REFUND"],
    reason: str,
    is_quality_issue: bool = False,
) -> str:
    """校验售后资格并创建【待用户确认】的售后草稿工单。"""
    user_id = get_current_user_id()
    with get_db_session() as db:
        user = db.scalar(select(User).where(User.user_id == user_id))
        order = db.scalar(select(Order).where(and_(Order.order_id == order_id.strip(), Order.user_id == user_id)))
        if not user or not order:
            return f"校验失败：未在您名下找到订单 {order_id}。"

        existing = db.scalar(
            select(AfterSalesTicket).where(
                and_(
                    AfterSalesTicket.order_id == order.order_id,
                    AfterSalesTicket.status == "APPROVED",
                    AfterSalesTicket.ticket_type.in_(["REFUND_ONLY", "RETURN_REFUND"]),
                )
            )
        )
        if existing:
            return f"该订单已有生效中的售后工单（{existing.ticket_id}），请勿重复提交。"

        eval_res = AfterSalesRulesEngine.evaluate_refund(
            order=order, user=user, ticket_type=ticket_type, is_quality_issue=is_quality_issue
        )
        if not eval_res.eligible:
            return f"售后资格校验未通过：{eval_res.reason_message}"

        now = datetime.now(timezone.utc)
        ticket_id = f"TKT{uuid.uuid4().hex[:10].upper()}"
        draft = AfterSalesTicket(
            ticket_id=ticket_id,
            order_id=order.order_id,
            user_id=user_id,
            ticket_type=ticket_type,
            reason=reason,
            calculated_refund_amount=eval_res.refund_amount,
            shipping_fee_covered=eval_res.shipping_fee_covered,
            status="PENDING_CONFIRM",
            audit_note=eval_res.reason_message,
            created_at=now,
            updated_at=now,
        )
        db.add(draft)

        return (
            f"DRAFT_CREATED|{ticket_id}|"
            f"已为您生成售后确认单（工单号: {ticket_id}）：\n"
            f"- 关联订单: {order.order_id} ({order.product_name})\n"
            f"- 售后类型: {ticket_type}\n"
            f"- 规则核算退款金额: ¥{eval_res.refund_amount}\n"
            f"- 退货运费承担: {'平台包运费' if eval_res.shipping_fee_covered else '需自行承担运费'}\n"
            f"- 规则依据: {eval_res.reason_message}\n"
            f"请在下方确认卡片中点击【确认提交】。"
        )


@tool
def prepare_address_change(order_id: str, new_address: str) -> str:
    """校验订单是否允许修改地址并生成【待用户确认】的地址修改草稿。"""
    user_id = get_current_user_id()
    with get_db_session() as db:
        order = db.scalar(select(Order).where(and_(Order.order_id == order_id.strip(), Order.user_id == user_id)))
        if not order:
            return f"未找到您名下的订单 {order_id}。"
        can_mod, msg = AfterSalesRulesEngine.can_modify_address(order)
        if not can_mod:
            return f"地址修改受限：{msg}"

        now = datetime.now(timezone.utc)
        ticket_id = f"ADDR{uuid.uuid4().hex[:8].upper()}"
        draft = AfterSalesTicket(
            ticket_id=ticket_id,
            order_id=order.order_id,
            user_id=user_id,
            ticket_type="ADDRESS_CHANGE",
            reason=f"修改地址为: {new_address}",
            status="PENDING_CONFIRM",
            audit_note=f"原地址: {PIIMasker.mask_address(order.shipping_address)}",
            created_at=now,
            updated_at=now,
        )
        db.add(draft)
        return (
            f"DRAFT_CREATED|{ticket_id}|"
            f"已校验通过并生成地址变更确认单（编号: {ticket_id}）：\n"
            f"- 原地址: {PIIMasker.mask_address(order.shipping_address)}\n"
            f"- 新地址: {PIIMasker.mask_address(new_address)}\n"
            f"请在下方确认卡片中点击【确认提交】。"
        )
