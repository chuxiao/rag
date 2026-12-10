"""rerank-svc entrypoint: bge-reranker-v2-m3 only."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

import rerank


def _warm() -> None:
    try:
        rerank.ensure_loaded()
    except Exception:  # surfaced via /healthz load_error; not fatal here
        pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warm, daemon=True, name="rerank-warmup").start()
    yield


app = FastAPI(title="rerank-svc", version="0.1.0", lifespan=lifespan)
app.include_router(rerank.router)


@app.get("/healthz")
def healthz() -> dict:
    loaded = rerank.is_loaded()
    return {
        "status": "ok",
        "service": "rerank-svc",
        "ready": loaded,
        "model": rerank.RERANK_MODEL_ID if loaded else None,
        "load_error": rerank.load_error(),
    }
