import time
import uuid
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import select

from app.agent.graph import cs_agent_graph, get_langfuse_callback
from app.core.security import PromptGuardrail, set_current_user_id
from app.db.database import get_db_session
from app.db.models import AfterSalesTicket, ChatSession, Order
from app.services.semantic_cache import SemanticCacheService


def ensure_session(session_id: str, user_id: str) -> None:
    now = datetime.now(timezone.utc)
    with get_db_session() as db:
        if not db.scalar(select(ChatSession).where(ChatSession.session_id == session_id)):
            db.add(ChatSession(session_id=session_id, user_id=user_id, mode="AI_AUTO", created_at=now, updated_at=now))


def confirm_ticket_cli(ticket_id: str, user_id: str) -> str:
    with get_db_session() as db:
        ticket = db.scalar(select(AfterSalesTicket).where(AfterSalesTicket.ticket_id == ticket_id))
        if not ticket or ticket.user_id != user_id:
            return "未找到可确认的工单。"
        ticket.status = "APPROVED"
        ticket.updated_at = datetime.now(timezone.utc)
        if ticket.ticket_type == "ADDRESS_CHANGE":
            order = db.scalar(select(Order).where(Order.order_id == ticket.order_id))
            if order:
                order.shipping_address = ticket.reason.replace("修改地址为: ", "").strip()
        return f"工单 {ticket_id} 已正式提交生效！（状态: APPROVED）"


def main() -> None:
    user_id = input("请输入测试用户ID（默认 u_1001）: ").strip() or "u_1001"
    session_id = f"CLI_{uuid.uuid4().hex[:8]}"
    set_current_user_id(user_id)
    ensure_session(session_id, user_id)
    cache_service = SemanticCacheService()
    history = []

    print(f"\n=== 已进入智能客服 CLI 测试（用户: {user_id} | 会话: {session_id}）===")
    while True:
        user_input = input("\n用户 > ").strip()
        if not user_input:
            continue
        if user_input.lower() == "exit":
            break

        t0 = time.perf_counter()
        is_safe, reject_msg = PromptGuardrail.check_input(user_input)
        if not is_safe:
            print(f"AI [护栏拦截] > {reject_msg}")
            continue

        cached_ans = cache_service.lookup(user_input)
        if cached_ans:
            cost_ms = int((time.perf_counter() - t0) * 1000)
            print(f"AI [语义缓存命中 | {cost_ms}ms | 0 Token] > {cached_ans}")
            history.extend([HumanMessage(content=user_input), AIMessage(content=cached_ans)])
            continue

        history.append(HumanMessage(content=user_input))
        cb = get_langfuse_callback(session_id, user_id)
        result = cs_agent_graph.invoke(
            {
                "messages": history,
                "session_id": session_id,
                "user_id": user_id,
                "intent": "",
                "sentiment_score": 0.0,
                "rag_citations": [],
                "pending_ticket_id": None,
                "need_human_handoff": False,
                "handoff_reason": None,
                "handoff_summary": None,
            },
            config={"callbacks": [cb]} if cb else {},
        )
        reply = result["messages"][-1].content
        cost_ms = int((time.perf_counter() - t0) * 1000)
        history = result["messages"]
        print(f"AI [Intent={result.get('intent')} | {cost_ms}ms] > {reply}")

        ticket_id = result.get("pending_ticket_id")
        if ticket_id:
            if input(f"[HITL 确认] 提交工单 {ticket_id}？(y/n): ").strip().lower() == "y":
                print("系统 >", confirm_ticket_cli(ticket_id, user_id))


if __name__ == "__main__":
    main()
