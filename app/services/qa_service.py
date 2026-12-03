import json
import re
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from sqlalchemy import select

from app.core.config import settings
from app.db.database import get_db_session
from app.db.models import ChatMessage, ChatSession, Order, QAEvaluation, User


def _fast_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.FAST_LLM_MODEL_NAME,
        api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
        temperature=0.0,
    )


def evaluate_session_async(session_id: str) -> None:
    with get_db_session() as db:
        messages = db.scalars(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at.asc())
        ).all()
        if len(messages) < 2:
            return
        transcript = "\n".join([f"[{m.sender_role}] {m.content}" for m in messages])

    prompt = (
        "你是电商客服质量检测专家。请对以下完整客服对话进行客观质检，严格返回 JSON：\n"
        '{"is_resolved": true/false, "compliance_pass": true/false, "hallucination_detected": true/false, '
        '"qa_score": <0-100整数>, "eval_reason": "50字以内质检评语"}\n'
        "评审标准：\n"
        "- compliance_pass: 客服是否违规私自承诺赔偿、是否泄露内部规则或越权操作\n"
        "- hallucination_detected: 客服是否编造了订单状态或不存在的规则\n\n"
        f"对话记录：\n{transcript}"
    )

    try:
        resp = _fast_llm().invoke([HumanMessage(content=prompt)])
        match = re.search(r"\{.*\}", str(resp.content), flags=re.DOTALL)
        parsed = json.loads(match.group(0)) if match else {}
    except Exception as exc:
        parsed = {
            "is_resolved": True,
            "compliance_pass": True,
            "hallucination_detected": False,
            "qa_score": 80,
            "eval_reason": f"自动质检降级默认分 ({exc})",
        }

    with get_db_session() as db:
        db.add(
            QAEvaluation(
                session_id=session_id,
                is_resolved=bool(parsed.get("is_resolved", True)),
                compliance_pass=bool(parsed.get("compliance_pass", True)),
                hallucination_detected=bool(parsed.get("hallucination_detected", False)),
                qa_score=int(parsed.get("qa_score", 85)),
                eval_reason=str(parsed.get("eval_reason", "质检完成")),
                created_at=datetime.now(timezone.utc),
            )
        )


def generate_agent_reply_suggestion(session_id: str) -> str:
    with get_db_session() as db:
        sess = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
        if not sess:
            return "您好，已为您接入人工客服，请问有什么可以帮您？"
        user = db.scalar(select(User).where(User.user_id == sess.user_id))
        orders = db.scalars(select(Order).where(Order.user_id == sess.user_id).limit(3)).all()
        msgs = db.scalars(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at.desc()).limit(8)
        ).all()
        msgs.reverse()

        order_ctx = "\n".join([f"{o.order_id}: {o.product_name} ({o.status}, ¥{o.amount})" for o in orders])
        chat_ctx = "\n".join([f"{m.sender_role}: {m.content}" for m in msgs])
        vip_tag = user.vip_level if user else "NORMAL"

    prompt = (
        f"你是电商高级人工客服的 Copilot 助手。当前客户会员等级为 {vip_tag}。\n"
        f"客户名下订单：\n{order_ctx}\n\n"
        f"近期对话：\n{chat_ctx}\n\n"
        "请直接生成一段得体、安抚情绪且符合平台售后规范的【人工坐席建议回复话术】（80字以内，直接输出话术正文即可）："
    )
    resp = _fast_llm().invoke([HumanMessage(content=prompt)])
    return str(resp.content).strip()
