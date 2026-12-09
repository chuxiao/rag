"""model-svc: /embed (Qwen3-Embedding MRL-512) + /rerank (bge-reranker-v2-m3).

CPU-only service (Mac containers have no GPU). Models download on first boot
from the HF mirror (HF_ENDPOINT) into the /models/hf volume and are warmed by
a background thread at startup; /healthz reports readiness so tests and
compose can wait for "ready" instead of a bare process-up signal.
"""

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

import embed
import rerank


def _warm() -> None:
    """Load both models in the background (sequential: bounds peak RAM)."""
    for module in (embed, rerank):
        try:
            module.ensure_loaded()
        except Exception:  # surfaced via /healthz load_error; not fatal here
            pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warm, daemon=True, name="model-warmup").start()
    yield


app = FastAPI(title="model-svc", version="0.1.0", lifespan=lifespan)
app.include_router(embed.router)
app.include_router(rerank.router)


@app.get("/healthz")
def healthz() -> dict:
    return {
        "status": "ok",
        "ready": embed.is_loaded() and rerank.is_loaded(),
        "embed_model": embed.EMBED_MODEL_ID if embed.is_loaded() else None,
        "rerank_model": rerank.RERANK_MODEL_ID if rerank.is_loaded() else None,
        "load_error": embed.load_error() or rerank.load_error(),
    }
