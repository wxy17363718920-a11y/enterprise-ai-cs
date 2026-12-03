from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+psycopg://cs_admin:cs_password_2026@127.0.0.1:5433/enterprise_cs"
    REDIS_URL: str = "redis://127.0.0.1:6380/0"

    JWT_SECRET_KEY: str = "replace-with-a-strong-random-secret-key-2026"
    JWT_ALGORITHM: str = "HS256"
    DEMO_ACCESS_CODE: str = "cs2026"
    AGENT_ADMIN_USER: str = "admin"
    AGENT_ADMIN_PASSWORD: str = "admin2026"

    LLM_BASE_URL: str = "https://api.deepseek.com/v1"
    LLM_API_KEY: str = ""
    LLM_MODEL_NAME: str = "deepseek-chat"
    FAST_LLM_MODEL_NAME: str = "deepseek-chat"

    BACKUP_LLM_BASE_URL: str = "https://api.siliconflow.cn/v1"
    BACKUP_LLM_API_KEY: str = ""
    BACKUP_LLM_MODEL_NAME: str = "deepseek-ai/DeepSeek-V3"

    # 端侧 llama.cpp 配置（与 edge-cloud-ai 共用本机 8081 端口 Q4_K_M 模型）
    EDGE_LLM_BASE_URL: str = "http://127.0.0.1:8081/v1"
    EDGE_LLM_MODEL: str = "qwen2.5-0.5b-instruct"
    CS_ONNX_INT8_PATH: str = "models/cs_router_int8.onnx"
    ONNX_CONFIDENCE_THRESHOLD: float = 0.72

    EMBEDDING_PROVIDER: str = "api"
    LOCAL_EMBEDDING_MODEL: str = "BAAI/bge-large-zh-v1.5"
    EMBEDDING_BASE_URL: str = "https://api.siliconflow.cn/v1"
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    EMBEDDING_DIM: int = 1024

    RERANK_API_URL: str = "https://api.siliconflow.cn/v1/rerank"
    RERANK_API_KEY: str = ""
    RERANK_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"

    VLM_BASE_URL: str = "https://api.siliconflow.cn/v1"
    VLM_API_KEY: str = ""
    VLM_MODEL_NAME: str = "Qwen/Qwen2.5-VL-72B-Instruct"

    RATE_LIMIT_MAX_REQUESTS: int = 15
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    SEMANTIC_CACHE_THRESHOLD: float = 0.80

    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
