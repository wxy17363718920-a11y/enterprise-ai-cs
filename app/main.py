import asyncio
import time
import traceback
import uuid
from datetime import datetime, timezone

import redis
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel
from sqlalchemy import and_, func, select

from app.agent.graph import cs_agent_graph, get_langfuse_callback
from app.api.ws_manager import ws_manager
from app.core.config import settings
from app.core.security import PIIMasker, PromptGuardrail, check_login_rate_limit, clear_login_failures, create_access_token, record_login_failure, set_current_user_id, verify_access_token, verify_admin_token, verify_secret_equal
from app.db.database import get_db_session
from app.db.models import AfterSalesTicket, ChatMessage, ChatSession, Order, QAEvaluation, SemanticCache, User
from app.rag.embeddings import EmbeddingClient
from app.rag.ingest import ingest_document_text, list_knowledge_docs
from app.services.qa_service import evaluate_session_async, generate_agent_reply_suggestion
from app.services.rate_limiter import RedisRateLimiter
from app.services.semantic_cache import SemanticCacheService
from app.services.vision_service import VisionAssessmentService

app = FastAPI(title="Enterprise AI Customer Service Platform v2", version="2.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

_cache_service: SemanticCacheService | None = None
_rate_limiter: RedisRateLimiter | None = None
_vision_service: VisionAssessmentService | None = None


def get_cache_service() -> SemanticCacheService:
    global _cache_service
    if _cache_service is None:
        _cache_service = SemanticCacheService()
    return _cache_service


def get_rate_limiter() -> RedisRateLimiter:
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RedisRateLimiter()
    return _rate_limiter


def get_vision_service() -> VisionAssessmentService:
    global _vision_service
    if _vision_service is None:
        _vision_service = VisionAssessmentService()
    return _vision_service



def _get_real_ip(request: Request) -> str:
    cf_ip = request.headers.get("CF-Connecting-IP")
    if cf_ip:
        return cf_ip.strip()
    xff = request.headers.get("X-Forwarded-For")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_daily_ai_budget(max_daily: int = 200) -> bool:
    day_key = f"cs:daily_ai_calls:{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    try:
        r = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
        cnt = r.incr(day_key)
        if cnt == 1:
            r.expire(day_key, 86400)
        return cnt <= max_daily
    except Exception:
        return True


class TokenRequest(BaseModel):
    user_id: str
    access_code: str = ""


class AdminLoginRequest(BaseModel):
    username: str
    password: str


class KnowledgeUploadRequest(BaseModel):
    doc_id: str | None = None
    doc_title: str
    content: str


class CachePromoteRequest(BaseModel):
    question: str
    answer: str


def get_auth_user(authorization: str = Header(...)) -> str:
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    return verify_access_token(token)



@app.middleware("http")
async def protect_agent_apis(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/agent/") and path != "/api/agent/login":
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return JSONResponse(status_code=401, content={"detail": "未登录或缺少管理员认证"})
        try:
            verify_admin_token(auth.removeprefix("Bearer ").strip())
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


from fastapi.responses import Response
from sqlalchemy import text as _sql_text


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health_check():
    t0 = time.perf_counter()
    pg_ok, redis_ok = False, False
    try:
        with get_db_session() as db:
            db.execute(_sql_text("SELECT 1"))
        pg_ok = True
    except Exception:
        pass
    try:
        r = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True, socket_timeout=2.0)
        redis_ok = bool(r.ping())
    except Exception:
        pass
    return {
        "status": "healthy" if (pg_ok and redis_ok) else "degraded",
        "postgres": "ok" if pg_ok else "error",
        "redis": "ok" if redis_ok else "error",
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }

@app.get("/")
def serve_customer_ui():
    return FileResponse("static/customer.html")


@app.get("/agent")
def serve_agent_ui():
    return FileResponse("static/agent.html")


@app.post("/api/auth/token")
def issue_token(req: TokenRequest, request: Request):
    client_ip = _get_real_ip(request)
    rate_key = f"user:{client_ip}"
    check_login_rate_limit(rate_key)
    if not verify_secret_equal(req.access_code.strip(), settings.DEMO_ACCESS_CODE):
        record_login_failure(rate_key)
        raise HTTPException(status_code=401, detail="访问口令错误，请联系管理员获取正确口令")
    clear_login_failures(rate_key)
    with get_db_session() as db:
        user = db.scalar(select(User).where(User.user_id == req.user_id))
        if not user:
            raise HTTPException(status_code=404, detail="用户不存在")
        token = create_access_token(user.user_id, role="USER")
        return {
            "access_token": token,
            "user": {"user_id": user.user_id, "username": user.username, "vip_level": user.vip_level},
        }


@app.post("/api/agent/login")
def admin_login(req: AdminLoginRequest, request: Request):
    client_ip = _get_real_ip(request)
    rate_key = f"admin:{client_ip}"
    check_login_rate_limit(rate_key)
    if not (verify_secret_equal(req.username.strip(), settings.AGENT_ADMIN_USER) and verify_secret_equal(req.password, settings.AGENT_ADMIN_PASSWORD)):
        record_login_failure(rate_key)
        raise HTTPException(status_code=401, detail="管理员账号或密码错误")
    clear_login_failures(rate_key)
    return {"access_token": create_access_token(req.username.strip(), role="ADMIN"), "username": req.username.strip()}


@app.post("/api/sessions")
def create_session(user_id: str = Depends(get_auth_user)):
    session_id = f"SES_{uuid.uuid4().hex[:10].upper()}"
    now = datetime.now(timezone.utc)
    with get_db_session() as db:
        db.add(ChatSession(session_id=session_id, user_id=user_id, mode="AI_AUTO", created_at=now, updated_at=now))
        db.flush()
        db.add(
            ChatMessage(
                session_id=session_id,
                sender_role="AI",
                content="您好！我是极客优选智能售后客服。我可以帮您查询订单物流、解答退换货政策、上传凭证定损或办理售后工单。",
                latency_ms=0,
                created_at=now,
            )
        )
    return {"session_id": session_id, "mode": "AI_AUTO"}


@app.get("/api/sessions/{session_id}/messages")
def restore_session_messages(session_id: str, user_id: str = Depends(get_auth_user)):
    with get_db_session() as db:
        sess = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
        if not sess or sess.user_id != user_id:
            raise HTTPException(status_code=404, detail="会话不存在或无权访问")
        msgs = db.scalars(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at.asc())
        ).all()
        pending_tickets = db.scalars(
            select(AfterSalesTicket).where(
                and_(AfterSalesTicket.user_id == user_id, AfterSalesTicket.status == "PENDING_CONFIRM")
            ).order_by(AfterSalesTicket.created_at.desc()).limit(1)
        ).all()
        ticket_card = None
        if pending_tickets:
            t = pending_tickets[0]
            ticket_card = {
                "ticket_id": t.ticket_id,
                "order_id": t.order_id,
                "ticket_type": t.ticket_type,
                "reason": t.reason,
                "refund_amount": str(t.calculated_refund_amount),
                "shipping_fee_covered": t.shipping_fee_covered,
                "audit_note": t.audit_note,
                "status": t.status,
            }
        return {
            "session_id": sess.session_id,
            "mode": sess.mode,
            "messages": [
                {
                    "sender_role": m.sender_role,
                    "content": m.content,
                    "citations": m.citations or [],
                    "latency_ms": m.latency_ms,
                }
                for m in msgs
            ],
            "pending_ticket": ticket_card,
        }


@app.post("/api/tickets/{ticket_id}/confirm")
async def confirm_ticket(ticket_id: str, user_id: str = Depends(get_auth_user)):
    def _confirm():
        with get_db_session() as db:
            t = db.scalar(select(AfterSalesTicket).where(AfterSalesTicket.ticket_id == ticket_id))
            if not t or t.user_id != user_id:
                raise HTTPException(status_code=404, detail="未找到可确认的工单")
            if t.status != "PENDING_CONFIRM":
                return {"status": t.status, "message": f"工单当前已为 {t.status} 状态"}

            order = db.scalar(select(Order).where(Order.order_id == t.order_id).with_for_update())
            if t.ticket_type in ("REFUND_ONLY", "RETURN_REFUND") and order and order.status in ("REFUNDING", "REFUNDED"):
                t.status = "CANCELLED"
                raise HTTPException(status_code=409, detail="该订单已在售后流程中，已自动拦截重复确认")
            t.status = "APPROVED"
            t.updated_at = datetime.now(timezone.utc)
            if order:
                if t.ticket_type == "ADDRESS_CHANGE":
                    order.shipping_address = t.reason.replace("修改地址为: ", "").strip()[:200]
                elif t.ticket_type in ("REFUND_ONLY", "RETURN_REFUND"):
                    order.status = "REFUNDING"
            return {
                "status": "APPROVED",
                "ticket_id": t.ticket_id,
                "message": f"工单 {t.ticket_id} 已正式确认提交生效！（订单状态已联动更新，核算退款：¥{t.calculated_refund_amount}）",
            }

    return await asyncio.to_thread(_confirm)


@app.post("/api/tickets/{ticket_id}/cancel")
async def cancel_ticket(ticket_id: str, user_id: str = Depends(get_auth_user)):
    def _cancel():
        with get_db_session() as db:
            t = db.scalar(select(AfterSalesTicket).where(AfterSalesTicket.ticket_id == ticket_id))
            if not t or t.user_id != user_id:
                raise HTTPException(status_code=404, detail="工单不存在")
            t.status = "CANCELLED"
            t.updated_at = datetime.now(timezone.utc)
            return {"status": "CANCELLED", "message": f"已取消草稿工单 {ticket_id}。"}

    return await asyncio.to_thread(_cancel)


def _save_message(session_id: str, role: str, content: str, citations: list | None = None, latency_ms: int = 0) -> None:
    with get_db_session() as db:
        db.add(
            ChatMessage(
                session_id=session_id,
                sender_role=role,
                content=content,
                citations=citations,
                latency_ms=latency_ms,
                created_at=datetime.now(timezone.utc),
            )
        )
        sess = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
        if sess:
            sess.updated_at = datetime.now(timezone.utc)


def _load_session_context(session_id: str, user_id: str) -> tuple[str, list]:
    with get_db_session() as db:
        sess = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
        if not sess or sess.user_id != user_id:
            raise PermissionError("无权访问该会话")
        msgs = db.scalars(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at.desc()).limit(10)
        ).all()
        msgs.reverse()
        lc_history = []
        for m in msgs:
            safe_text = PIIMasker.mask_text(m.content[:600])
            if m.sender_role == "USER":
                lc_history.append(HumanMessage(content=safe_text))
            elif m.sender_role in ("AI", "HUMAN_AGENT"):
                lc_history.append(AIMessage(content=safe_text))
        return sess.mode, lc_history


def _get_ticket_dict(ticket_id: str) -> dict | None:
    with get_db_session() as db:
        t = db.scalar(select(AfterSalesTicket).where(AfterSalesTicket.ticket_id == ticket_id))
        if not t:
            return None
        return {
            "ticket_id": t.ticket_id,
            "order_id": t.order_id,
            "ticket_type": t.ticket_type,
            "reason": t.reason,
            "refund_amount": str(t.calculated_refund_amount),
            "shipping_fee_covered": t.shipping_fee_covered,
            "audit_note": t.audit_note,
            "status": t.status,
        }


async def _stream_ai_pipeline(websocket: WebSocket, session_id: str, user_id: str, user_text: str, lc_history: list) -> dict | None:
    t0 = time.perf_counter()
    set_current_user_id(user_id)

    # 1. 安全护栏校验
    is_safe, reject_msg = PromptGuardrail.check_input(user_text)
    if not is_safe:
        cost = int((time.perf_counter() - t0) * 1000)
        await asyncio.to_thread(_save_message, session_id, "AI", reject_msg, None, cost)
        await websocket.send_json({"type": "ai_message", "content": reject_msg, "intent": "GUARDRAIL_BLOCK", "latency_ms": cost})
        return None

    # 2. 语义缓存查找
    cached = await asyncio.to_thread(get_cache_service().lookup, user_text)
    if cached:
        cost = int((time.perf_counter() - t0) * 1000)
        await asyncio.to_thread(_save_message, session_id, "AI", cached, None, cost)
        await websocket.send_json(
            {"type": "ai_message", "content": cached, "intent": "SEMANTIC_CACHE", "cache_hit": True, "latency_ms": cost}
        )
        return None

    # 3. LangGraph 多模式流式推送（节点状态 + Token 流式输出）
    await websocket.send_json({"type": "ai_status", "status": "🔍 正在分析您的意图与情绪..."})

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cb = get_langfuse_callback(session_id, user_id)
    config = {"callbacks": [cb]} if cb else {}
    init_state = {
        "messages": lc_history,
        "session_id": session_id,
        "user_id": user_id,
        "intent": "",
        "route_source": "",
        "sentiment_score": 0.0,
        "rag_citations": [],
        "pending_ticket_id": None,
        "need_human_handoff": False,
        "handoff_reason": None,
        "handoff_summary": None,
    }

    def _run_stream():
        set_current_user_id(user_id)
        try:
            for mode, chunk in cs_agent_graph.stream(init_state, config=config, stream_mode=["updates", "messages"]):
                loop.call_soon_threadsafe(queue.put_nowait, ("item", mode, chunk))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc), None))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None, None))

    worker_task = asyncio.create_task(asyncio.to_thread(_run_stream))

    stream_started = False
    full_reply_parts: list[str] = []
    final_intent = ""
    citations: list = []
    pending_ticket_id: str | None = None
    need_human_handoff = False
    handoff_summary: str | None = None
    escalate_reply: str | None = None

    while True:
        kind, mode, chunk = await queue.get()
        if kind == "done":
            break
        if kind == "error":
            await worker_task
            print(f"[AI_PIPELINE_ERROR] {mode}")
            await websocket.send_json({"type": "system_notice", "content": "⚠️ AI 服务暂时繁忙，请稍后再试。"})
            return None

        if mode == "messages":
            msg_chunk, metadata = chunk
            node_name = metadata.get("langgraph_node", "")
            if node_name in ("rag_answer", "business_agent", "chitchat") and not isinstance(msg_chunk, ToolMessage):
                delta = msg_chunk.content if isinstance(msg_chunk.content, str) else ""
                if delta and not getattr(msg_chunk, "tool_call_chunks", None):
                    if not stream_started:
                        await websocket.send_json({"type": "ai_stream_start"})
                        stream_started = True
                    full_reply_parts.append(delta)
                    await websocket.send_json({"type": "ai_stream_chunk", "delta": delta})

        elif mode == "updates":
            for node_name, output in chunk.items():
                if not isinstance(output, dict):
                    continue
                if node_name == "analyze_and_route":
                    final_intent = f"{output.get('intent', '')} · {output.get('route_source', '')}".strip(" ·")
                    if output.get("need_human_handoff"):
                        await websocket.send_json({"type": "ai_status", "status": "🎧 正在为您同步历史记录并转接人工坐席..."})
                    elif final_intent.startswith("POLICY_FAQ"):
                        await websocket.send_json({"type": "ai_status", "status": "📚 正在检索售后规则库 (Hybrid + Rerank)..."})
                    else:
                        await websocket.send_json({"type": "ai_status", "status": "📦 正在核验订单权限与业务工具..."})

                elif node_name == "rag_answer":
                    citations = output.get("rag_citations") or []
                    if output.get("need_human_handoff"):
                        need_human_handoff = True
                    elif not stream_started and output.get("messages"):
                        text = str(output["messages"][-1].content)
                        await websocket.send_json({"type": "ai_stream_start"})
                        stream_started = True
                        full_reply_parts.append(text)
                        await websocket.send_json({"type": "ai_stream_chunk", "delta": text})

                elif node_name == "chitchat":
                    if output.get("route_source"):
                        final_intent = f"CHITCHAT · {output.get('route_source')}"
                    if not stream_started and output.get("messages"):
                        escalate_reply = str(output["messages"][-1].content)

                elif node_name == "business_agent":
                    last_m = output["messages"][-1] if output.get("messages") else None
                    if last_m and getattr(last_m, "tool_calls", None):
                        await websocket.send_json({"type": "ai_status", "status": "🔧 正在安全调用后台订单/规则引擎..."})
                    elif last_m and not stream_started and getattr(last_m, "content", ""):
                        escalate_reply = str(last_m.content)

                elif node_name == "secure_tools":
                    if output.get("pending_ticket_id"):
                        pending_ticket_id = output["pending_ticket_id"]
                    if stream_started:
                        full_reply_parts.append("\n")
                        await websocket.send_json({"type": "ai_stream_chunk", "delta": "\n"})
                    await websocket.send_json({"type": "ai_status", "status": "✍️ 正在整理核验结果..."})

                elif node_name == "block_unsafe":
                    if output.get("messages"):
                        escalate_reply = str(output["messages"][-1].content)
                elif node_name == "escalate_to_human":
                    need_human_handoff = True
                    handoff_summary = output.get("handoff_summary")
                    if output.get("messages"):
                        escalate_reply = str(output["messages"][-1].content)

    await worker_task

    final_reply = "".join(full_reply_parts).strip()
    if escalate_reply and not final_reply:
        final_reply = escalate_reply
        if not stream_started:
            await websocket.send_json({"type": "ai_stream_start"})
            stream_started = True
        await websocket.send_json({"type": "ai_stream_chunk", "delta": escalate_reply})

    cost = int((time.perf_counter() - t0) * 1000)
    await asyncio.to_thread(_save_message, session_id, "AI", final_reply, citations, cost)

    ticket_card = await asyncio.to_thread(_get_ticket_dict, pending_ticket_id) if pending_ticket_id else None

    if not stream_started:
        await websocket.send_json({"type": "ai_status", "status": ""})
    if stream_started:
        await websocket.send_json(
            {
                "type": "ai_stream_end",
                "intent": final_intent,
                "citations": citations,
                "latency_ms": cost,
                "ticket_card": ticket_card,
                "need_human_handoff": need_human_handoff,
            }
        )

    if need_human_handoff:
        if not handoff_summary:
            def _fetch_sum():
                with get_db_session() as db:
                    s = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
                    return s.handoff_summary if s else ""
            handoff_summary = await asyncio.to_thread(_fetch_sum)
        return {"session_id": session_id, "user_id": user_id, "summary": handoff_summary}
    return None


@app.websocket("/ws/chat/{session_id}")
async def customer_ws(websocket: WebSocket, session_id: str):
    token = websocket.query_params.get("token")
    if not token:
        await websocket.close(code=4001)
        return
    try:
        user_id = verify_access_token(token)
        await asyncio.to_thread(_load_session_context, session_id, user_id)
    except Exception:
        await websocket.close(code=4003)
        return

    await ws_manager.connect_user(session_id, websocket)
    try:
        while True:
            data = await websocket.receive_json()
            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
                continue
            user_text = (data.get("content") or "").strip()
            image_data_url = data.get("image_data_url")
            if not user_text and not image_data_url:
                continue

            # Redis 限流校验
            allowed, ttl = await asyncio.to_thread(get_rate_limiter().check_allowed, user_id)
            if not allowed:
                await websocket.send_json({"type": "system_notice", "content": f"⚠️ 发送过于频繁，请在 {ttl} 秒后再试。"})
                continue

            if not await asyncio.to_thread(_check_daily_ai_budget, 200):
                await websocket.send_json({"type": "system_notice", "content": "⚠️ 今日站内 AI 演示总配额已达上限，请明日再试。"})
                continue

            # 多模态图片凭证定损（强校验格式与大小防 SSRF/DoS）
            vision_note = ""
            if image_data_url:
                if (
                    not isinstance(image_data_url, str)
                    or not image_data_url.startswith(("data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,"))
                    or len(image_data_url) > 1_500_000
                ):
                    await websocket.send_json({"type": "system_notice", "content": "⚠️ 图片格式不受支持或体积超过 1MB 安全限制。"})
                    continue
                await websocket.send_json({"type": "ai_status", "status": "📷 正在调用多模态视觉模型定损..."})
                v_res = await asyncio.to_thread(get_vision_service().assess_image, image_data_url, user_text)
                vision_note = (
                    f"\n\n【系统多模态定损核验结果】物品: {v_res.get('item_desc', '商品')} | "
                    f"严重程度: {v_res.get('severity', '未知')} | "
                    f"is_quality_issue={v_res.get('is_quality_issue', False)} | 结论: {v_res.get('summary')}"
                )
                await websocket.send_json({"type": "system_notice", "content": f"📷 AI 定损识别：{v_res.get('summary')}"})

            display_msg = user_text or "[已上传售后凭证照片]"
            await asyncio.to_thread(_save_message, session_id, "USER", display_msg + vision_note)
            mode, lc_history = await asyncio.to_thread(_load_session_context, session_id, user_id)

            if mode == "HUMAN_HANDLING":
                await ws_manager.broadcast_to_agents(
                    {"type": "user_message", "session_id": session_id, "user_id": user_id, "content": display_msg + vision_note}
                )
                continue
            if mode == "CLOSED":
                await websocket.send_json({"type": "system_notice", "content": "该会话已结束，请点击右上角新建会话。"})
                continue

            try:
                handoff_info = await _stream_ai_pipeline(websocket, session_id, user_id, display_msg + vision_note, lc_history)
                if handoff_info:
                    await ws_manager.broadcast_to_agents({"type": "new_handoff", **handoff_info})
            except WebSocketDisconnect:
                raise
            except Exception:
                traceback.print_exc()
                await websocket.send_json({"type": "system_notice", "content": "⚠️ 本次推理出现网络波动，请重试。"})
    except WebSocketDisconnect:
        ws_manager.disconnect_user(session_id)


# ================= 人工坐席工作台 & LLMOps 数据飞轮接口 =================

@app.get("/api/agent/metrics")
async def get_dashboard_metrics():
    def _query():
        with get_db_session() as db:
            total_sessions = db.scalar(select(func.count()).select_from(ChatSession)) or 0
            handoff_sessions = db.scalar(
                select(func.count()).select_from(ChatSession).where(ChatSession.handoff_summary.is_not(None))
            ) or 0
            cache_hits = db.scalar(select(func.coalesce(func.sum(SemanticCache.hit_count), 0))) or 0
            avg_latency = db.scalar(
                select(func.avg(ChatMessage.latency_ms)).where(
                    and_(ChatMessage.sender_role == "AI", ChatMessage.latency_ms > 0)
                )
            ) or 0
            avg_qa = db.scalar(select(func.avg(QAEvaluation.qa_score))) or 0
            handoff_rate = round((handoff_sessions / total_sessions * 100), 1) if total_sessions else 0.0
            return {
                "total_sessions": total_sessions,
                "handoff_rate": handoff_rate,
                "cache_hits": int(cache_hits),
                "avg_latency_ms": int(avg_latency),
                "avg_qa_score": round(float(avg_qa), 1),
            }

    return await asyncio.to_thread(_query)


@app.get("/api/agent/sessions")
async def list_agent_sessions():
    def _query():
        with get_db_session() as db:
            rows = db.execute(
                select(ChatSession, User.username, User.vip_level)
                .join(User, ChatSession.user_id == User.user_id)
                .order_by(ChatSession.updated_at.desc())
                .limit(30)
            ).all()
            return [
                {
                    "session_id": s.session_id,
                    "user_id": s.user_id,
                    "username": uname,
                    "vip_level": vip,
                    "mode": s.mode,
                    "sentiment_score": s.sentiment_score,
                    "handoff_summary": s.handoff_summary,
                    "updated_at": s.updated_at.isoformat(),
                }
                for s, uname, vip in rows
            ]

    return await asyncio.to_thread(_query)


@app.get("/api/agent/sessions/{session_id}/messages")
async def get_agent_session_messages(session_id: str):
    def _query():
        with get_db_session() as db:
            msgs = db.scalars(
                select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at.asc())
            ).all()
            return [
                {
                    "sender_role": m.sender_role,
                    "content": m.content,
                    "latency_ms": m.latency_ms,
                    "created_at": m.created_at.isoformat(),
                }
                for m in msgs
            ]

    return await asyncio.to_thread(_query)


@app.get("/api/agent/sessions/{session_id}/suggestion")
async def get_copilot_suggestion(session_id: str):
    suggestion = await asyncio.to_thread(generate_agent_reply_suggestion, session_id)
    return {"suggestion": suggestion}


@app.post("/api/agent/sessions/{session_id}/takeover")
async def takeover_session(session_id: str):
    def _takeover():
        with get_db_session() as db:
            sess = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
            if not sess:
                raise HTTPException(status_code=404, detail="会话不存在")
            sess.mode = "HUMAN_HANDLING"
            sess.handoff_summary = sess.handoff_summary or "[人工坐席主动介入接管]"
            sess.updated_at = datetime.now(timezone.utc)
        try:
            r = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
            r.setex(f"cs:session_mode:{session_id}", 86400, "HUMAN_HANDLING")
        except Exception:
            pass

    await asyncio.to_thread(_takeover)
    await ws_manager.send_to_user(
        session_id,
        {"type": "mode_changed", "mode": "HUMAN_HANDLING", "notice": "专属人工客服已主动接入您的会话，为您提供服务。"},
    )
    return {"status": "HUMAN_HANDLING"}


@app.post("/api/agent/sessions/{session_id}/release")
async def release_to_ai(session_id: str):
    def _release():
        with get_db_session() as db:
            sess = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
            if not sess:
                raise HTTPException(status_code=404, detail="会话不存在")
            sess.mode = "AI_AUTO"
            sess.low_confidence_count = 0
            sess.updated_at = datetime.now(timezone.utc)
        try:
            r = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
            r.delete(f"cs:session_mode:{session_id}")
        except Exception:
            pass

    await asyncio.to_thread(_release)
    await ws_manager.send_to_user(
        session_id,
        {"type": "mode_changed", "mode": "AI_AUTO", "notice": "人工坐席已将当前会话交回智能客服继续服务。"},
    )
    return {"status": "AI_AUTO"}


@app.post("/api/agent/sessions/{session_id}/close")
async def close_session(session_id: str, background_tasks: BackgroundTasks):
    def _close():
        with get_db_session() as db:
            sess = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
            if sess:
                sess.mode = "CLOSED"
                sess.updated_at = datetime.now(timezone.utc)
        try:
            r = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
            r.delete(f"cs:session_mode:{session_id}")
        except Exception:
            pass

    await asyncio.to_thread(_close)
    await ws_manager.send_to_user(session_id, {"type": "system_notice", "content": "本次服务已结束，感谢您的咨询！"})
    background_tasks.add_task(evaluate_session_async, session_id)
    return {"status": "CLOSED", "message": "会话已关闭，已触发后台异步自动质检！"}


@app.get("/api/agent/qa")
async def list_qa_evaluations():
    def _query():
        with get_db_session() as db:
            items = db.scalars(select(QAEvaluation).order_by(QAEvaluation.id.desc()).limit(20)).all()
            return [
                {
                    "session_id": x.session_id,
                    "is_resolved": x.is_resolved,
                    "compliance_pass": x.compliance_pass,
                    "hallucination_detected": x.hallucination_detected,
                    "qa_score": x.qa_score,
                    "eval_reason": x.eval_reason,
                    "created_at": x.created_at.isoformat(),
                }
                for x in items
            ]

    return await asyncio.to_thread(_query)


@app.get("/api/agent/knowledge")
async def get_knowledge_docs():
    return await asyncio.to_thread(list_knowledge_docs)


@app.post("/api/agent/knowledge/upload")
async def upload_knowledge_doc(req: KnowledgeUploadRequest):
    doc_id = req.doc_id or f"DOC_{uuid.uuid4().hex[:8].upper()}"
    count = await asyncio.to_thread(ingest_document_text, doc_id, req.doc_title, req.content, "web_upload")
    return {"doc_id": doc_id, "doc_title": req.doc_title, "chunk_count": count, "message": f"成功热更新 {count} 个切片！"}


@app.post("/api/agent/cache/promote")
async def promote_to_semantic_cache(req: CachePromoteRequest):
    def _save():
        vec = EmbeddingClient().embed_query(req.question)
        with get_db_session() as db:
            db.add(SemanticCache(question_text=req.question.strip(), answer_text=req.answer.strip(), embedding=vec, hit_count=0))
        return {"message": "已成功沉淀至企业语义缓存库！下次相似提问将直接 50ms 零成本命中。"}

    return await asyncio.to_thread(_save)



@app.get("/api/my/orders")
def get_my_orders(user_id: str = Depends(get_auth_user)):
    with get_db_session() as db:
        orders = db.scalars(
            select(Order).where(Order.user_id == user_id).order_by(Order.created_at.desc())
        ).all()
        return [
            {
                "order_id": o.order_id,
                "product_name": o.product_name,
                "category": o.category,
                "amount": str(o.amount),
                "status": o.status,
                "logistics_no": o.logistics_no or "暂未揽收",
                "shipping_address": PIIMasker.mask_address(o.shipping_address),
            }
            for o in orders
        ]


@app.get("/api/agent/sessions/{session_id}/customer-orders")
def get_session_customer_orders(session_id: str):
    with get_db_session() as db:
        sess = db.scalar(select(ChatSession).where(ChatSession.session_id == session_id))
        if not sess:
            return {"user": None, "orders": []}
        user = db.scalar(select(User).where(User.user_id == sess.user_id))
        orders = db.scalars(
            select(Order).where(Order.user_id == sess.user_id).order_by(Order.created_at.desc())
        ).all()
        return {
            "user": {
                "user_id": user.user_id,
                "username": user.username,
                "vip_level": user.vip_level,
                "phone": PIIMasker.mask_phone(user.phone or ""),
            } if user else None,
            "orders": [
                {
                    "order_id": o.order_id,
                    "product_name": o.product_name,
                    "amount": str(o.amount),
                    "status": o.status,
                    "logistics_no": o.logistics_no or "暂未揽收",
                }
                for o in orders
            ],
        }


@app.websocket("/ws/agent")
async def agent_ws(websocket: WebSocket):
    token = websocket.query_params.get("token")
    if not token:
        await websocket.close(code=4001)
        return
    try:
        verify_admin_token(token)
    except Exception:
        await websocket.close(code=4003)
        return
    await ws_manager.connect_agent(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            if data.get("type") == "agent_reply":
                sid = data["session_id"]
                text = (data.get("content") or "").strip()
                if not text:
                    continue
                await asyncio.to_thread(_save_message, sid, "HUMAN_AGENT", text)
                await ws_manager.send_to_user(sid, {"type": "agent_message", "content": text})
    except WebSocketDisconnect:
        ws_manager.disconnect_agent(websocket)
