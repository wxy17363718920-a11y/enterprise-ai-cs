import json
import re
from datetime import datetime, timezone
from typing import Annotated, TypedDict

import redis
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from sqlalchemy import select

from app.agent.tools import (
    create_after_sales_draft,
    list_my_recent_orders,
    prepare_address_change,
    query_order_detail,
)
from app.core.config import settings
from app.core.llm import build_edge_slm, build_resilient_llm, is_edge_llamacpp_online
from app.core.security import get_current_user_id, set_current_user_id
from app.db.database import get_db_session
from app.db.models import ChatSession, User
from app.engines.cs_onnx_router import OnnxCSRouter
from app.rag.retriever import HybridRetriever

_retriever: HybridRetriever | None = None
_onnx_router: OnnxCSRouter | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def get_onnx_router() -> OnnxCSRouter:
    global _onnx_router
    if _onnx_router is None:
        _onnx_router = OnnxCSRouter()
    return _onnx_router


def _get_user_role(user_id: str) -> str:
    with get_db_session() as db:
        user = db.scalar(select(User).where(User.user_id == user_id))
        return user.vip_level if user else "NORMAL"


@tool
def search_after_sales_policy(query: str) -> str:
    """检索平台官方售后服务、退换货时效、运费承担、延迟赔付、会员权益及发票政策。"""
    role = _get_user_role(get_current_user_id())
    rules, top_sim = get_retriever().search(query, top_k=2, user_role=role)
    if not rules or top_sim < 0.35:
        return "知识库中未检索到高置信度的相关售后政策（或无权访问），建议转人工客服确认。"
    blocks = [f"【规则来源：{r.doc_title} - {r.section_title}】\n{r.parent_content}" for r in rules]
    return "\n\n---\n\n".join(blocks)


ALL_TOOLS = [
    list_my_recent_orders,
    query_order_detail,
    create_after_sales_draft,
    prepare_address_change,
    search_after_sales_policy,
]


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str
    user_id: str
    intent: str
    route_source: str
    sentiment_score: float
    rag_citations: list[dict]
    pending_ticket_id: str | None
    need_human_handoff: bool
    handoff_reason: str | None
    handoff_summary: str | None


def _parse_json_safe(text: str, default: dict) -> dict:
    try:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception:
        pass
    return default


def get_langfuse_callback(session_id: str, user_id: str):
    if not (settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY):
        return None
    try:
        from langfuse.callback import CallbackHandler
        return CallbackHandler(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
            session_id=session_id,
            user_id=user_id,
        )
    except ImportError:
        try:
            from langfuse.langchain import CallbackHandler
            return CallbackHandler()
        except Exception:
            return None


def analyze_and_route_node(state: AgentState) -> dict:
    """三级端边云混合路由：0ms正则 -> <2ms端侧ONNX INT8(置信度门控) -> 云端LLM兜底"""
    last_msg = str(state["messages"][-1].content).strip()

    # 1. 0ms 强规则快路由
    if re.search(r"(转人工|找人工|人工客服|投诉专员)", last_msg):
        return {
            "intent": "HUMAN_AGENT",
            "route_source": "Fast-Path (0ms)",
            "sentiment_score": -0.5,
            "need_human_handoff": True,
            "handoff_reason": "Fast-Path 命中用户主动要求转人工",
        }
    if re.search(r"ORD\d{4,}", last_msg, re.IGNORECASE) or "【系统多模态定损核验结果】" in last_msg:
        return {
            "intent": "ORDER_BUSINESS",
            "route_source": "Fast-Path (0ms)",
            "sentiment_score": 0.0,
            "need_human_handoff": False,
            "handoff_reason": None,
        }

    # 2. 端侧 ONNX Runtime INT8 毫秒级路由（置信度 >= 0.72 直接生效，无需联网调路由LLM）
    onnx_res = get_onnx_router().predict(last_msg)
    if onnx_res and onnx_res["confidence"] >= settings.ONNX_CONFIDENCE_THRESHOLD:
        intent = onnx_res["intent"]
        src = f"ONNX-INT8 ({onnx_res['latency_ms']}ms · 置信度{onnx_res['confidence']:.2f})"
        if intent == "HUMAN_AGENT":
            return {
                "intent": intent,
                "route_source": src,
                "sentiment_score": -0.7,
                "need_human_handoff": True,
                "handoff_reason": "端侧 ONNX 模型识别到负面/人工诉求",
            }
        return {
            "intent": intent,
            "route_source": src,
            "sentiment_score": 0.0,
            "need_human_handoff": False,
            "handoff_reason": None,
        }

    # 3. 端侧置信度不足时，级联上云调用轻量大模型精准复核
    fast_llm = build_resilient_llm(settings.FAST_LLM_MODEL_NAME, temperature=0.0, streaming=False)
    prompt = (
        "你是电商客服路由与情绪分析器。请分析用户最新一句话，严格返回 JSON：\n"
        '{"intent": "POLICY_FAQ | ORDER_BUSINESS | HUMAN_AGENT | CHITCHAT", '
        '"sentiment_score": <-1.0到1.0浮点数，明显辱骂/愤怒/威胁投诉<=-0.6>, '
        '"reason": "简短原因"}\n'
        f"\n用户输入：{last_msg}"
    )
    resp = fast_llm.invoke([HumanMessage(content=prompt)])
    parsed = _parse_json_safe(
        str(resp.content),
        {"intent": "ORDER_BUSINESS", "sentiment_score": 0.0, "reason": "默认路由"},
    )
    intent = parsed.get("intent", "ORDER_BUSINESS")
    sentiment = float(parsed.get("sentiment_score", 0.0))

    need_handoff = intent == "HUMAN_AGENT" or sentiment <= -0.6
    handoff_reason = (
        "用户主动要求转接人工坐席" if intent == "HUMAN_AGENT"
        else (f"检测到用户情绪负面（情绪分: {sentiment}）" if sentiment <= -0.6 else None)
    )
    return {
        "intent": intent,
        "route_source": "Cloud-Router (级联复核)",
        "sentiment_score": sentiment,
        "need_human_handoff": need_handoff,
        "handoff_reason": handoff_reason,
    }


def block_unsafe_node(state: AgentState) -> dict:
    return {
        "messages": [
            AIMessage(content="🛡️ [端侧 ONNX 安全引擎拦截] 检测到疑似越权或指令覆盖请求，已在本地毫秒级阻断，请直接描述您的订单售后问题。")
        ]
    }


def chitchat_node(state: AgentState) -> dict:
    """闲聊节点优先调度本机端侧 llama.cpp (0 API 费用)，未启动时无缝回退云端"""
    last_msg = str(state["messages"][-1].content)
    msgs = [
        SystemMessage(content="你是极客优选官方智能客服，请简短礼貌地回应用户问候或感谢，并询问是否需要查询订单或售后帮助。"),
        HumanMessage(content=last_msg),
    ]
    if is_edge_llamacpp_online():
        edge_llm = build_edge_slm(temperature=0.3, streaming=True).with_fallbacks(
            [build_resilient_llm(settings.FAST_LLM_MODEL_NAME, temperature=0.3, streaming=True)]
        )
        resp = edge_llm.invoke(msgs)
        return {"messages": [resp], "route_source": f"{state.get('route_source', '')} → 端侧llama.cpp"}

    fast_llm = build_resilient_llm(settings.FAST_LLM_MODEL_NAME, temperature=0.3, streaming=True)
    resp = fast_llm.invoke(msgs)
    return {"messages": [resp]}


def _rewrite_query_with_history(messages: list[BaseMessage], current_query: str) -> str:
    if len(messages) <= 2:
        return current_query
    if len(current_query) > 25 and not re.search(r"(那|它|这个|那个|运费|多久|怎么赔)", current_query):
        return current_query

    recent = []
    for m in messages[-5:-1]:
        role = "用户" if isinstance(m, HumanMessage) else "客服"
        recent.append(f"{role}: {str(m.content)[:100]}")
    fast_llm = build_resilient_llm(settings.FAST_LLM_MODEL_NAME, temperature=0.0, streaming=False)
    prompt = (
        "结合以下历史对话，将用户最新一句追问改写为一个语义完整、不依赖上下文的检索问句（直接输出改写后的问句，不超过30字）：\n"
        + "\n".join(recent)
        + f"\n用户最新追问：{current_query}"
    )
    try:
        rewritten = str(fast_llm.invoke([HumanMessage(content=prompt)]).content).strip()
        return rewritten or current_query
    except Exception:
        return current_query


def rag_answer_node(state: AgentState) -> dict:
    raw_query = str(state["messages"][-1].content)
    search_query = _rewrite_query_with_history(state["messages"], raw_query)
    user_role = _get_user_role(state["user_id"])

    rules, top_sim = get_retriever().search(search_query, top_k=3, user_role=user_role)

    if not rules or top_sim < 0.35:
        should_escalate = False
        with get_db_session() as db:
            sess = db.scalar(select(ChatSession).where(ChatSession.session_id == state["session_id"]))
            if sess:
                sess.low_confidence_count += 1
                if sess.low_confidence_count >= 2:
                    should_escalate = True
        if should_escalate:
            return {
                "need_human_handoff": True,
                "handoff_reason": "连续多轮未在知识库命中高置信度规则，自动升级人工处理",
            }
        return {
            "messages": [
                AIMessage(content="抱歉，当前权限范围内暂未查到相关规则说明。您可以尝试换个问法，或回复“转人工”由专属客服为您核实。")
            ],
            "rag_citations": [],
        }

    context_text = "\n\n".join(
        [f"[来源 {i+1}: {r.doc_title} - {r.section_title}]\n{r.parent_content}" for i, r in enumerate(rules)]
    )
    citations = [
        {
            "doc_id": r.doc_id,
            "doc_title": r.doc_title,
            "section_title": f"{r.section_title} (改写检索: {search_query})" if search_query != raw_query else r.section_title,
            "score": r.score,
        }
        for r in rules
    ]

    llm = build_resilient_llm(settings.LLM_MODEL_NAME, temperature=0.1, streaming=True)
    sys_prompt = (
        f"你是极客优选官方智能客服（当前客户等级: {user_role}）。请【严格依据】以下检索到的平台官方规则回答用户问题：\n"
        "1. 禁止编造规则中不存在的赔付金额、天数或承诺；\n"
        "2. 回答末尾用简洁的【规则依据：章节名称】标明出处；\n"
        "3. 如果规则未覆盖用户问题，请坦诚说明并建议转人工。\n\n"
        f"参考规则：\n{context_text}"
    )
    resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=search_query)])
    return {"messages": [resp], "rag_citations": citations}


def business_agent_node(state: AgentState) -> dict:
    llm = build_resilient_llm(settings.LLM_MODEL_NAME, temperature=0.1, streaming=True, tools=ALL_TOOLS)
    sys_prompt = SystemMessage(
        content=(
            "你是极客优选企业级智能售后客服，负责协助用户查询订单、查询物流、申请退换货及修改未发货地址。\n"
            "必须严格遵守以下工作准则：\n"
            "1. 永远不要猜测或编造订单状态与退款金额，必须先调用工具查询真实结果；\n"
            "2. 如果用户没提供订单号，主动调用 list_my_recent_orders 帮用户列出最近订单并询问具体操作哪一单；\n"
            "3. 如果上下文包含【系统多模态定损核验结果】且提示 is_quality_issue=True，调用 create_after_sales_draft 时务必传入 is_quality_issue=True；\n"
            "4. 涉及退换货或改地址时，必须调用 create_after_sales_draft 或 prepare_address_change 生成【待确认工单】，"
            "并在回复中明确引导用户在确认卡片上点击“确认提交”。"
        )
    )
    resp = llm.invoke([sys_prompt] + state["messages"])
    return {"messages": [resp]}


_raw_tool_node = ToolNode(ALL_TOOLS)


def secure_tools_node(state: AgentState) -> dict:
    set_current_user_id(state["user_id"])
    result = _raw_tool_node.invoke(state)
    pending_ticket_id = state.get("pending_ticket_id")
    for msg in result.get("messages", []):
        if isinstance(msg, ToolMessage) and isinstance(msg.content, str):
            if msg.content.startswith("DRAFT_CREATED|"):
                parts = msg.content.split("|", 2)
                if len(parts) >= 2:
                    pending_ticket_id = parts[1]
    return {"messages": result["messages"], "pending_ticket_id": pending_ticket_id}


def escalate_to_human_node(state: AgentState) -> dict:
    fast_llm = build_resilient_llm(settings.FAST_LLM_MODEL_NAME, temperature=0.1, streaming=False)
    history_lines = []
    for m in state["messages"][-8:]:
        role = "用户" if isinstance(m, HumanMessage) else "AI"
        if isinstance(m.content, str) and m.content.strip():
            history_lines.append(f"{role}: {m.content[:200]}")

    summary_prompt = (
        "请将以下客服对话浓缩为一份给人工坐席的交接摘要（100字以内），格式包含：\n"
        "【核心诉求】/【涉及订单】/【用户情绪】/【AI已处理进度】\n\n"
        + "\n".join(history_lines)
    )
    summary_resp = fast_llm.invoke([HumanMessage(content=summary_prompt)])
    handoff_summary = str(summary_resp.content).strip()

    reason = state.get("handoff_reason") or "转接人工客服"
    now = datetime.now(timezone.utc)

    with get_db_session() as db:
        sess = db.scalar(select(ChatSession).where(ChatSession.session_id == state["session_id"]))
        if sess:
            sess.mode = "HUMAN_HANDLING"
            sess.sentiment_score = state.get("sentiment_score", 0.0)
            sess.handoff_summary = f"[{reason}]\n{handoff_summary}"
            sess.updated_at = now

    try:
        r = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
        r.setex(f"cs:session_mode:{state['session_id']}", 86400, "HUMAN_HANDLING")
    except Exception:
        pass

    return {
        "need_human_handoff": True,
        "handoff_summary": handoff_summary,
        "messages": [
            AIMessage(
                content=(
                    f"已为您优先转接专属人工客服（原因：{reason}）。\n"
                    "您的历史对话与订单排查进度已同步给人工坐席，请稍候，坐席将在第一时间为您处理。"
                )
            )
        ],
    }


def route_after_analysis(state: AgentState) -> str:
    if state.get("need_human_handoff"):
        return "escalate_to_human"
    intent = state.get("intent")
    if intent == "BLOCK_UNSAFE":
        return "block_unsafe"
    if intent == "POLICY_FAQ":
        return "rag_answer"
    if intent == "CHITCHAT":
        return "chitchat"
    return "business_agent"


def route_after_rag(state: AgentState) -> str:
    if state.get("need_human_handoff"):
        return "escalate_to_human"
    return END


def route_after_business(state: AgentState) -> str:
    last_msg = state["messages"][-1]
    if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
        return "secure_tools"
    return END


def build_cs_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("analyze_and_route", analyze_and_route_node)
    workflow.add_node("block_unsafe", block_unsafe_node)
    workflow.add_node("chitchat", chitchat_node)
    workflow.add_node("rag_answer", rag_answer_node)
    workflow.add_node("business_agent", business_agent_node)
    workflow.add_node("secure_tools", secure_tools_node)
    workflow.add_node("escalate_to_human", escalate_to_human_node)

    workflow.add_edge(START, "analyze_and_route")
    workflow.add_conditional_edges("analyze_and_route", route_after_analysis)
    workflow.add_edge("block_unsafe", END)
    workflow.add_edge("chitchat", END)
    workflow.add_conditional_edges("rag_answer", route_after_rag)
    workflow.add_conditional_edges("business_agent", route_after_business)
    workflow.add_edge("secure_tools", "business_agent")
    workflow.add_edge("escalate_to_human", END)
    return workflow.compile()


cs_agent_graph = build_cs_graph()
