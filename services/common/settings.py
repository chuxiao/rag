"""Shared runtime settings for all services (pydantic-settings).

Environment variable names are fixed by the plan and must not change:
PG_DSN / MILVUS_URI / MINIO_ENDPOINT / REDIS_URL / OLLAMA_BASE / MODEL_SVC_BASE.
Values default to the local `make up` stack (host-side endpoints).
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    PG_DSN: str = "postgresql://rag:rag@localhost:5433/rag"
    MILVUS_URI: str = "http://localhost:19530"
    MINIO_ENDPOINT: str = "localhost:9000"
    REDIS_URL: str = "redis://localhost:6379/0"
    OLLAMA_BASE: str = "http://host.docker.internal:11434"
    MODEL_SVC_BASE: str = "http://model-svc:8001"


settings = Settings()
