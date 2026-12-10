"""embed-svc entrypoint: Qwen3-Embedding only."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

import embed


def _warm() -> None:
    try:
        embed.ensure_loaded()
    except Exception:  # surfaced via /healthz load_error; not fatal here
        pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warm, daemon=True, name="embed-warmup").start()
    yield


app = FastAPI(title="embed-svc", version="0.1.0", lifespan=lifespan)
app.include_router(embed.router)


@app.get("/healthz")
def healthz() -> dict:
    loaded = embed.is_loaded()
    return {
        "status": "ok",
        "service": "embed-svc",
        "ready": loaded,
        "model": embed.EMBED_MODEL_ID if loaded else None,
        "load_error": embed.load_error(),
    }
