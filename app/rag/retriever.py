import re
from dataclasses import dataclass

import redis
from rank_bm25 import BM25Okapi
from sqlalchemy import or_, select

from app.core.config import settings
from app.db.database import get_db_session
from app.db.models import KnowledgeChunk
from app.rag.embeddings import EmbeddingClient, OptionalReranker


@dataclass
class RetrievedRule:
    doc_id: str
    doc_title: str
    section_title: str
    parent_content: str
    score: float


def tokenize_zh_en(text: str) -> list[str]:
    alnum = re.findall(r"[a-zA-Z0-9]+", text.lower())
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return alnum + zh_chars + zh_bigrams


_BM25_CACHE: dict = {"version": None, "rows": [], "bm25": None}


class HybridRetriever:
    def __init__(self) -> None:
        self.embedder = EmbeddingClient()
        self.reranker = OptionalReranker()
        self.redis = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)

    def _get_kb_version(self) -> str:
        try:
            return self.redis.get("cs:kb_version") or "0"
        except redis.RedisError:
            return "0"

    def _get_bm25_index(self) -> tuple[list[dict], BM25Okapi | None]:
        ver = self._get_kb_version()
        if _BM25_CACHE["version"] == ver and _BM25_CACHE["bm25"] is not None:
            return _BM25_CACHE["rows"], _BM25_CACHE["bm25"]

        with get_db_session() as db:
            all_rows = db.execute(
                select(
                    KnowledgeChunk.doc_id,
                    KnowledgeChunk.doc_title,
                    KnowledgeChunk.section_title,
                    KnowledgeChunk.parent_content,
                    KnowledgeChunk.child_content,
                    KnowledgeChunk.metadata_,
                )
            ).all()

        if not all_rows:
            return [], None

        cached_rows = [
            {
                "doc_id": r.doc_id,
                "doc_title": r.doc_title,
                "section_title": r.section_title or "",
                "parent_content": r.parent_content,
                "child_content": r.child_content,
                "allowed_roles": (r.metadata_ or {}).get("allowed_roles"),
            }
            for r in all_rows
        ]
        bm25 = BM25Okapi([tokenize_zh_en(x["child_content"]) for x in cached_rows])
        _BM25_CACHE["version"] = ver
        _BM25_CACHE["rows"] = cached_rows
        _BM25_CACHE["bm25"] = bm25
        return cached_rows, bm25

    def search(self, query: str, top_k: int = 3, user_role: str = "NORMAL") -> tuple[list[RetrievedRule], float]:
        query_vec = self.embedder.embed_query(query)

        with get_db_session() as db:
            dist_expr = KnowledgeChunk.embedding.cosine_distance(query_vec)
            role_filter = or_(
                KnowledgeChunk.metadata_.contains({"allowed_roles": [user_role]}),
                KnowledgeChunk.metadata_["allowed_roles"].is_(None),
            )
            dense_rows = db.execute(
                select(
                    KnowledgeChunk.doc_id,
                    KnowledgeChunk.doc_title,
                    KnowledgeChunk.section_title,
                    KnowledgeChunk.parent_content,
                    (1.0 - dist_expr).label("similarity"),
                )
                .where(role_filter)
                .order_by(dist_expr)
                .limit(20)
            ).all()

        cached_rows, bm25 = self._get_bm25_index()
        if not cached_rows or bm25 is None:
            return [], 0.0

        top_dense_sim = float(dense_rows[0].similarity) if dense_rows else 0.0

        bm25_scores = bm25.get_scores(tokenize_zh_en(query))
        bm25_ranked = [
            idx
            for idx in sorted(range(len(cached_rows)), key=lambda i: bm25_scores[i], reverse=True)
            if bm25_scores[idx] > 0
            and (cached_rows[idx]["allowed_roles"] is None or user_role in cached_rows[idx]["allowed_roles"])
        ][:20]

        # Best-Rank 父章节去重后再做 RRF 融合，彻底消除长章节多子块累加偏置
        rrf_k = 60
        parent_map: dict[str, dict] = {}

        seen_dense: set[str] = set()
        d_rank = 0
        for row in dense_rows:
            key = f"{row.doc_id}:{row.section_title}"
            if key in seen_dense:
                continue
            seen_dense.add(key)
            entry = parent_map.setdefault(
                key,
                {
                    "doc_id": row.doc_id,
                    "doc_title": row.doc_title,
                    "section_title": row.section_title or "",
                    "parent_content": row.parent_content,
                    "rrf_score": 0.0,
                },
            )
            entry["rrf_score"] += 1.0 / (rrf_k + d_rank + 1)
            d_rank += 1

        seen_bm25: set[str] = set()
        b_rank = 0
        for idx in bm25_ranked:
            row = cached_rows[idx]
            key = f"{row['doc_id']}:{row['section_title']}"
            if key in seen_bm25:
                continue
            seen_bm25.add(key)
            entry = parent_map.setdefault(
                key,
                {
                    "doc_id": row["doc_id"],
                    "doc_title": row["doc_title"],
                    "section_title": row["section_title"],
                    "parent_content": row["parent_content"],
                    "rrf_score": 0.0,
                },
            )
            entry["rrf_score"] += 1.0 / (rrf_k + b_rank + 1)
            b_rank += 1

        candidates = list(parent_map.values())
        reranked = self.reranker.rerank(query, candidates, top_k=top_k)

        results = [
            RetrievedRule(
                doc_id=d["doc_id"],
                doc_title=d["doc_title"],
                section_title=d["section_title"],
                parent_content=d["parent_content"],
                score=round(d.get("rerank_score", d["rrf_score"]), 4),
            )
            for d in reranked
        ]
        return results, top_dense_sim
