import hashlib
import re
from typing import Optional

import redis
from sqlalchemy import select

from app.core.config import settings
from app.db.database import get_db_session
from app.db.models import SemanticCache
from app.rag.embeddings import EmbeddingClient


class SemanticCacheService:
    PERSONAL_ACTION_KEYWORDS = re.compile(
        r"(ORD\d+|我的订单|查一下订单|物流|快递到哪|申请退款|我要退货|改地址|修改地址|转人工|投诉)"
    )

    def __init__(self) -> None:
        self.redis_client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
        self.embedder = EmbeddingClient()

    def is_cacheable(self, query: str) -> bool:
        return not bool(self.PERSONAL_ACTION_KEYWORDS.search(query))

    def lookup(self, query: str) -> Optional[str]:
        if not self.is_cacheable(query):
            return None

        normalized = query.strip().lower()
        exact_key = f"cs:exact_cache:{hashlib.md5(normalized.encode('utf-8')).hexdigest()}"

        try:
            cached = self.redis_client.get(exact_key)
            if cached:
                return cached
        except redis.RedisError:
            pass

        query_vec = self.embedder.embed_query(query)
        with get_db_session() as db:
            dist_expr = SemanticCache.embedding.cosine_distance(query_vec)
            row = db.execute(
                select(SemanticCache, (1.0 - dist_expr).label("similarity"))
                .order_by(dist_expr)
                .limit(1)
            ).first()

            if row and float(row.similarity) >= settings.SEMANTIC_CACHE_THRESHOLD:
                cache_item: SemanticCache = row[0]
                cache_item.hit_count += 1
                answer = cache_item.answer_text
                try:
                    self.redis_client.setex(exact_key, 3600, answer)
                except redis.RedisError:
                    pass
                return answer

        return None
