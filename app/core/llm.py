import httpx
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from app.core.config import settings


def is_edge_llamacpp_online() -> bool:
    health_url = settings.EDGE_LLM_BASE_URL.replace("/v1", "") + "/health"
    try:
        return httpx.get(health_url, timeout=0.4).status_code == 200
    except Exception:
        return False


def build_edge_slm(temperature: float = 0.3, streaming: bool = True) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.EDGE_LLM_MODEL,
        api_key="local-llamacpp",
        base_url=settings.EDGE_LLM_BASE_URL,
        temperature=temperature,
        streaming=streaming,
        max_retries=0,
        timeout=15.0,
    )


def build_resilient_llm(
    model_name: str | None = None,
    temperature: float = 0.1,
    streaming: bool = True,
    tools: list | None = None,
) -> Runnable:
    primary = ChatOpenAI(
        model=model_name or settings.LLM_MODEL_NAME,
        api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
        temperature=temperature,
        streaming=streaming,
        max_retries=2,
        timeout=30.0,
    )
    primary_bound: Runnable = primary.bind_tools(tools) if tools else primary
    fallbacks: list[Runnable] = []

    backup_key = settings.BACKUP_LLM_API_KEY
    if not backup_key and "siliconflow" in settings.EMBEDDING_BASE_URL:
        backup_key = settings.EMBEDDING_API_KEY
    if backup_key and backup_key != "your-embedding-api-key":
        backup = ChatOpenAI(
            model=settings.BACKUP_LLM_MODEL_NAME,
            api_key=backup_key,
            base_url=settings.BACKUP_LLM_BASE_URL,
            temperature=temperature,
            streaming=streaming,
            max_retries=1,
            timeout=30.0,
        )
        fallbacks.append(backup.bind_tools(tools) if tools else backup)

    # 无工具绑定场景下，加入本机 llama.cpp 作为终极离线降级保底
    if not tools and is_edge_llamacpp_online():
        fallbacks.append(build_edge_slm(temperature=temperature, streaming=streaming))

    return primary_bound.with_fallbacks(fallbacks) if fallbacks else primary_bound
