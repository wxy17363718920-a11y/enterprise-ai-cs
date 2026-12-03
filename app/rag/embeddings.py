import os
from typing import List
import httpx
from openai import OpenAI

from app.core.config import settings

_LOCAL_MODEL_CACHE = {}


class EmbeddingClient:
    def __init__(self) -> None:
        self.provider = settings.EMBEDDING_PROVIDER.lower()
        self._local_model = None

        if self.provider == "local":
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            model_name = settings.LOCAL_EMBEDDING_MODEL
            if model_name not in _LOCAL_MODEL_CACHE:
                from sentence_transformers import SentenceTransformer
                _LOCAL_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
            self._local_model = _LOCAL_MODEL_CACHE[model_name]
        else:
            if not settings.EMBEDDING_API_KEY:
                raise ValueError("请在 .env 中配置有效的 EMBEDDING_API_KEY！")
            self.client = OpenAI(
                api_key=settings.EMBEDDING_API_KEY,
                base_url=settings.EMBEDDING_BASE_URL,
                timeout=30.0,
            )
            self.model = settings.EMBEDDING_MODEL_NAME

    def embed_texts(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        cleaned = [t.replace("\n", " ").strip() or "empty" for t in texts]
        if self.provider == "local":
            vecs = self._local_model.encode(cleaned, normalize_embeddings=True, batch_size=batch_size)
            return vecs.tolist()

        vectors: List[List[float]] = []
        for i in range(0, len(cleaned), batch_size):
            batch = cleaned[i : i + batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            for item in resp.data:
                vectors.append(item.embedding)
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]


class OptionalReranker:
    """支持阿里云百炼 gte-rerank / 通用 /v1/rerank 接口，异常时无缝降级"""

    def __init__(self) -> None:
        self.rerank_url = settings.RERANK_API_URL
        self.rerank_key = settings.RERANK_API_KEY
        self.model = settings.RERANK_MODEL_NAME

    def rerank(self, query: str, docs: list[dict], top_k: int = 3) -> list[dict]:
        if not docs:
            return []
        if self.rerank_url and self.rerank_key:
            try:
                if "dashscope" in self.rerank_url:
                    payload = {
                        "model": self.model,
                        "input": {"query": query, "documents": [d["parent_content"] for d in docs]},
                        "parameters": {"top_n": top_k, "return_documents": False},
                    }
                else:
                    payload = {
                        "model": self.model,
                        "query": query,
                        "documents": [d["parent_content"] for d in docs],
                        "top_n": top_k,
                    }
                resp = httpx.post(
                    self.rerank_url,
                    headers={"Authorization": f"Bearer {self.rerank_key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=10.0,
                )
                resp.raise_for_status()
                body = resp.json()
                results = body.get("output", {}).get("results") or body.get("results") or []
                reranked = []
                for r in results:
                    doc = dict(docs[r["index"]])
                    doc["rerank_score"] = float(r["relevance_score"])
                    doc["rerank_mode"] = self.model
                    reranked.append(doc)
                if reranked:
                    return reranked
            except Exception:
                pass

        q_chars = set(c for c in query.lower() if c.strip())
        for d in docs:
            text_lower = d["parent_content"].lower()
            overlap = sum(1 for c in q_chars if c in text_lower) / max(len(q_chars), 1)
            d["rerank_score"] = d.get("rrf_score", 0.0) * 30 + overlap * 0.15
            d["rerank_mode"] = "fallback_heuristic"
        docs.sort(key=lambda x: x["rerank_score"], reverse=True)
        return docs[:top_k]
