from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal

from app.db.models import Order, User


@dataclass
class RefundEvaluationResult:
    eligible: bool
    reason_message: str
    refund_amount: Decimal
    shipping_fee_covered: bool


class AfterSalesRulesEngine:
    @staticmethod
    def evaluate_refund(
        order: Order,
        user: User,
        ticket_type: str,
        is_quality_issue: bool,
    ) -> RefundEvaluationResult:
        if order.status == "CANCELLED":
            return RefundEvaluationResult(False, "该订单已取消，无法重复申请售后。", Decimal("0.00"), False)

        if order.status in ("REFUNDING", "REFUNDED"):
            return RefundEvaluationResult(False, f"该订单当前已在售后处理中（状态: {order.status}），请勿重复提交。", Decimal("0.00"), False)

        if order.status == "PENDING_SHIPMENT":
            if ticket_type == "RETURN_REFUND":
                return RefundEvaluationResult(False, "订单尚未发货，无需退货，请选择【仅退款】。", Decimal("0.00"), False)
            return RefundEvaluationResult(True, "订单尚未发出，符合极速全额退款条件。", order.amount, False)

        if order.status == "SHIPPED":
            return RefundEvaluationResult(
                False,
                "订单已在配送途中（建议联系人工尝试拦截快递，或签收拒收后再发起退货退款）。",
                Decimal("0.00"),
                False,
            )

        if order.status in ("DELIVERED", "COMPLETED"):
            if ticket_type == "REFUND_ONLY" and not is_quality_issue:
                return RefundEvaluationResult(
                    False,
                    "商品已签收，非质量/破损问题不支持【仅退款】，请申请【退货退款】。",
                    Decimal("0.00"),
                    False,
                )

            if order.category == "FRESH_FOOD" and not is_quality_issue:
                return RefundEvaluationResult(
                    False,
                    "生鲜类商品不支持7天无理由退货；如存在变质坏果，请上传坏果照片走质量问题理赔。",
                    Decimal("0.00"),
                    False,
                )

            max_days = 15 if user.vip_level == "SVIP" else 7
            days_since_delivered = 0
            if order.delivered_at:
                days_since_delivered = (datetime.now(timezone.utc) - order.delivered_at).days

            if not is_quality_issue and days_since_delivered > max_days:
                return RefundEvaluationResult(
                    False,
                    f"订单已签收 {days_since_delivered} 天，超出当前会员等级（{user.vip_level}）的 {max_days} 天无理由退货期限。",
                    Decimal("0.00"),
                    False,
                )

            shipping_covered = is_quality_issue or (user.vip_level == "SVIP")
            return RefundEvaluationResult(
                True,
                f"校验通过（会员等级: {user.vip_level}，签收 {days_since_delivered} 天，质量问题: {'是' if is_quality_issue else '否'}）。",
                order.amount,
                shipping_covered,
            )

        return RefundEvaluationResult(False, f"当前订单状态（{order.status}）暂不支持自助售后。", Decimal("0.00"), False)

    @staticmethod
    def can_modify_address(order: Order) -> tuple[bool, str]:
        if order.status == "PENDING_SHIPMENT":
            return True, "订单尚未发货，支持直接修改收货地址。"
        return False, f"订单当前状态为 {order.status}，无法直接更改地址，如需转寄请转人工客服处理。"
