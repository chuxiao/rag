"""Shared runtime settings for all services (pydantic-settings).

Environment variable names are fixed by the plan and must not change:
PG_DSN / MILVUS_URI / MINIO_ENDPOINT / REDIS_URL / OLLAMA_BASE /
EMBED_SVC_BASE / RERANK_SVC_BASE.
Values default to the local `make up` stack (host-side endpoints).

Task 6 additions (controller ruling 5 + evidence store):
- MILVUS_TARGETS: comma-separated Milvus URIs written by the ingest writer;
  empty/unset -> [MILVUS_URI] (local single instance). Production dual-active
  = 2 URIs, zero code change.
- MINIO_ACCESS_KEY / MINIO_SECRET_KEY / MINIO_SECURE: evidence-bucket
  credentials (compose default minioadmin/minioadmin over plain HTTP).
- OLLAMA_MODEL: chat model used for the document-level contextual prefix.
- RERANK_TIMEOUT_S / RERANK_CANDIDATES (Task 7 + final review): rerank
  timeout and candidate budget; both degrade to fused RRF order on expiry.
Note for HOST-side callers (pytest / make ingest): EMBED_SVC_BASE,
RERANK_SVC_BASE and OLLAMA_BASE default to in-compose names; override them
with the published ports, e.g. EMBED_SVC_BASE=http://127.0.0.1:8001
RERANK_SVC_BASE=http://127.0.0.1:8003 OLLAMA_BASE=http://127.0.0.1:11434
(the Makefile `ingest` target and tests/test_ingest.py do this).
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
    EMBED_SVC_BASE: str = "http://embed-svc:8001"
    RERANK_SVC_BASE: str = "http://rerank-svc:8001"

    MILVUS_TARGETS: str = ""  # comma-separated; empty -> [MILVUS_URI]
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin"
    MINIO_SECURE: bool = False
    OLLAMA_MODEL: str = "qwen3:8b"

    # Task 7 (R10): /rerank httpx timeout; on expiry retrieval falls back to
    # fused RRF order and counts the degradation.
    RERANK_TIMEOUT_S: float = 1.5

    # Final-review ruling (T7 deferred minor): the rerank candidate budget is
    # env-tunable like the timeout. Default 20 = the CPU budget from
    # docs/notes/baseline.md (~2.3s upper bound); production GPU can raise it
    # without a code change.
    RERANK_CANDIDATES: int = 20


def milvus_targets() -> list[str]:
    """Parse MILVUS_TARGETS; fall back to the single settings.MILVUS_URI."""
    raw = (settings.MILVUS_TARGETS or "").strip()
    if not raw:
        return [settings.MILVUS_URI]
    targets = [uri.strip() for uri in raw.split(",") if uri.strip()]
    return targets or [settings.MILVUS_URI]


settings = Settings()
