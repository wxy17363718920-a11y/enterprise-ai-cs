# 企业级全链路 AI 智能售后客服与坐席协同中台 (enterprise-ai-cs)

基于 **Python + FastAPI + LangGraph + PostgreSQL (pgvector) + Redis + WebSocket + ONNX Runtime** 构建的企业级智能售后平台。

## 系统架构图

```mermaid
flowchart TD
    U[PC / 手机端用户] -->|JWT + WSS| GW[FastAPI 安全网关 & Redis 限流]
    GW --> G1[Prompt 注入护栏 + ONNX INT8 端侧路由]
    G1 -->|简单闲聊| EDGE[本机 llama.cpp 离线小模型 / 轻路由]
    G1 -->|高频政策| CACHE[两级语义缓存 L1 Redis 0ms / L2 pgvector]
    G1 -->|复杂政策| RAG[父子索引混合检索 pgvector+BM25+Best-Rank RRF+Rerank + RBAC SQL前置隔离]
    G1 -->|订单业务 / 破损图| AG[LangGraph 业务 Agent + 视觉模型定损]
    AG --> T1[防越权 Tool: ContextVar注入user_id + 确定性规则引擎]
    T1 -->|高危写操作| HITL[二次确认卡片 + Postgres FOR UPDATE 行锁]
    AG -->|负面情绪/低置信度| HO[锁死 HUMAN_HANDLING + AI 交接摘要]
    HO <-->|WSS| WB[人工坐席 Copilot 工作台 & 异步 Auto-QA 质检]
```

## 核心工程亮点与实测指标
- **安全防越权与并发锁**：工具层强制通过 JWT ContextVar 注入 user_id 杜绝 IDOR 越权；退款算价解耦至确定性规则引擎；确认工单采用 FOR UPDATE 行锁防并发双退；对抗测试集注入拦截率 **100% (10/10)**，误杀率 **0% (0/5)**。
- **高精度 RAG 与权限隔离**：父子文档索引保护跨页表格；采用 Best-Rank 父章节去重消除 RRF 长度偏置；SQL 层落地 allowed_roles 前置隔离（普通用户越权泄露 **0%**，SVIP 专属召回 **100%**）。
- **低延迟与高可用**：两级语义缓存 L1 Redis 命中耗时 **0ms / 0 Token**；结合端侧 ONNX INT8 置信度级联路由与多模型容灾降级。

## 快速启动
```bash
cp .env.example .env
./run.sh
```
- 用户端：http://127.0.0.1:8000 | 坐席后台：http://127.0.0.1:8000/agent | 健康探针：GET /health
- 自动化测试：PYTHONPATH=. python3 -m pytest -v && PYTHONPATH=. python3 -m scripts.eval_ablation
