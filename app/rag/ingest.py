import re
from pathlib import Path

import redis
from sqlalchemy import delete, func, select

from app.core.config import settings
from app.db.database import get_db_session
from app.db.models import KnowledgeChunk, SemanticCache
from app.rag.embeddings import EmbeddingClient


def _bump_kb_version() -> None:
    try:
        r = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
        r.incr("cs:kb_version")
    except redis.RedisError:
        pass


def parse_markdown_text(raw_text: str, doc_id: str, doc_title: str) -> list[dict]:
    has_h2 = bool(re.search(r"^##\s+", raw_text, flags=re.MULTILINE))
    if has_h2:
        sections = re.split(r"(?=^##\s+)", raw_text, flags=re.MULTILINE)
    else:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
        sections = [f"## 片段 {idx+1}\n{p}" for idx, p in enumerate(paragraphs)]

    records: list[dict] = []
    for sec in sections:
        sec = sec.strip()
        if not sec or (sec.startswith("# ") and not sec.startswith("## ")):
            continue

        lines = sec.splitlines()
        section_title = lines[0].lstrip("#").strip()
        parent_content = sec

        buffer: list[str] = []
        for line in lines[1:]:
            stripped = line.strip()
            if not stripped or stripped.startswith("| :---"):
                continue
            if stripped.startswith("|") and stripped.endswith("|"):
                records.append(
                    {
                        "doc_id": doc_id,
                        "doc_title": doc_title,
                        "section_title": section_title,
                        "parent_content": parent_content,
                        "child_content": f"[{section_title}] {stripped}",
                    }
                )
            else:
                buffer.append(stripped)
                if sum(len(x) for x in buffer) >= 180:
                    records.append(
                        {
                            "doc_id": doc_id,
                            "doc_title": doc_title,
                            "section_title": section_title,
                            "parent_content": parent_content,
                            "child_content": f"[{section_title}] " + " ".join(buffer),
                        }
                    )
                    buffer = []
        if buffer:
            records.append(
                {
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "section_title": section_title,
                    "parent_content": parent_content,
                    "child_content": f"[{section_title}] " + " ".join(buffer),
                }
            )
    return records


def ingest_document_text(
    doc_id: str,
    doc_title: str,
    raw_text: str,
    source_name: str = "upload",
    allowed_roles: list[str] | None = None,
) -> int:
    embedder = EmbeddingClient()
    chunks = parse_markdown_text(raw_text, doc_id=doc_id, doc_title=doc_title)
    if not chunks:
        return 0
    roles = allowed_roles or ["NORMAL", "VIP", "SVIP"]
    vectors = embedder.embed_texts([c["child_content"] for c in chunks])
    with get_db_session() as db:
        db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.doc_id == doc_id))
        for chunk, vec in zip(chunks, vectors):
            db.add(
                KnowledgeChunk(
                    doc_id=chunk["doc_id"],
                    doc_title=chunk["doc_title"],
                    section_title=chunk["section_title"],
                    parent_content=chunk["parent_content"],
                    child_content=chunk["child_content"],
                    embedding=vec,
                    metadata_={"source": source_name, "allowed_roles": roles},
                )
            )
    _bump_kb_version()
    return len(chunks)


def list_knowledge_docs() -> list[dict]:
    with get_db_session() as db:
        rows = db.execute(
            select(KnowledgeChunk.doc_id, KnowledgeChunk.doc_title, func.count(KnowledgeChunk.id))
            .group_by(KnowledgeChunk.doc_id, KnowledgeChunk.doc_title)
        ).all()
        return [{"doc_id": r[0], "doc_title": r[1], "chunk_count": r[2]} for r in rows]


def run_ingest() -> None:
    policy_path = Path("data/after_sales_policy.md")
    if not policy_path.exists():
        raise FileNotFoundError(f"未找到知识库文档: {policy_path.resolve()}")

    c1 = ingest_document_text(
        doc_id="DOC_POLICY_2026",
        doc_title="极客优选售后服务与赔付规范（2026版）",
        raw_text=policy_path.read_text(encoding="utf-8"),
        source_name="after_sales_policy.md",
        allowed_roles=["NORMAL", "VIP", "SVIP"],
    )

    # 新增 SVIP 专属权限文档，用于演示 RAG 文档级 RBAC 前置隔离
    svip_doc = (
        "## 1. SVIP 专属极速信任直赔权益\n"
        "本条款仅针对 SVIP 尊享会员生效，普通用户无权享受或查询：\n"
        "SVIP 会员每年享有 2 次「极速信任直赔」隐藏权益：单笔订单金额 200 元以内的小额破损，无需寄回商品即可极速直接退款，并额外获赠 20 元无门槛补偿券。"
    )
    c2 = ingest_document_text(
        doc_id="DOC_SVIP_PERKS_2026",
        doc_title="SVIP 会员专属隐藏直赔手册",
        raw_text=svip_doc,
        source_name="svip_internal.md",
        allowed_roles=["SVIP"],
    )
    print(f"入库完成：公开规则 {c1} 条切片 + SVIP专属权限规则 {c2} 条切片。")

    embedder = EmbeddingClient()
    seed_faqs = [
        (
            "你们平台什么时候发货？",
            "现货普通订单会在付款后 48 小时内揽收发货（大促期间为 72 小时内）；如超过承诺时效未揽收，每延迟 24 小时将赔付订单金额 5% 的无门槛红包（单笔上限 50 元）。",
        ),
        (
            "怎么开发票？支持增值税专用发票吗？",
            "订单确认收货后 24 小时内系统会自动开具电子普通发票，您可以在“订单详情-申请开票”下载 PDF；如需增值税专用发票，请提供公司名称、税号、开户行及账号联系人工坐席登记。",
        ),
        (
            "支持7天无理由退货吗？运费谁出？",
            "数码电子与服饰鞋包类支持签收次日起 7 天无理由退货（SVIP 会员享 15 天），生鲜食品不支持无理由退货。运费方面：质量问题由平台全额承担；无理由退货普通用户自理，SVIP 会员由平台全额包运费。",
        ),
    ]
    faq_vectors = embedder.embed_texts([q for q, _ in seed_faqs])

    with get_db_session() as db:
        db.execute(delete(SemanticCache))
        for (q, a), vec in zip(seed_faqs, faq_vectors):
            db.add(SemanticCache(question_text=q, answer_text=a, embedding=vec, hit_count=0))

    print("高频 FAQ 语义缓存与权限元数据已写入完成！")


if __name__ == "__main__":
    run_ingest()
