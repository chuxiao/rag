"""/rerank router: bge-reranker-v2-m3 cross-encoder (CPU).

Pairs (query, text) are scored by a single forward pass each; the logit goes
through sigmoid so scores live in (0, 1). Returns candidates sorted by score
descending as [{index, score}] with the ORIGINAL text index, truncated to
top_n. top50->top5 usage arrives with the retrieval task (design spec 3.7).
"""

import threading
from typing import Optional

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RERANK_MODEL_ID = "BAAI/bge-reranker-v2-m3"  # pinned HF repo id
MAX_LENGTH = 512  # cross-encoder input cap: keeps CPU latency predictable
BATCH_SIZE = 8

router = APIRouter()

_tokenizer = None
_model = None
_load_error: Optional[str] = None
_lock = threading.Lock()


class RerankRequest(BaseModel):
    query: str = Field(min_length=1)
    texts: list[str] = Field(min_length=1)
    top_n: Optional[int] = Field(default=None, ge=1)


class RankedItem(BaseModel):
    index: int
    score: float


def is_loaded() -> bool:
    return _model is not None


def load_error() -> Optional[str]:
    return _load_error


def ensure_loaded() -> None:
    """Same load discipline as embed.ensure_loaded (sticky error, lock-guarded)."""
    global _tokenizer, _model, _load_error
    with _lock:
        if _model is not None:
            return
        if _load_error is not None:
            raise HTTPException(503, f"rerank model unavailable: {_load_error}")
        try:
            _tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL_ID)
            _model = AutoModelForSequenceClassification.from_pretrained(
                RERANK_MODEL_ID, dtype=torch.float32
            )
            _model.eval()
        except Exception as exc:
            _load_error = f"{type(exc).__name__}: {exc}"
            _tokenizer = None
            _model = None
            raise HTTPException(503, f"rerank model load failed: {_load_error}") from exc


def _score_pairs(query: str, texts: list[str]) -> list[float]:
    pairs = [[query, text] for text in texts]
    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[start : start + BATCH_SIZE]
            enc = _tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            logits = _model(**enc).logits.view(-1).float()
            scores.extend(torch.sigmoid(logits).tolist())
    return scores


@router.post("/rerank", response_model=list[RankedItem])
def rerank(request: RerankRequest) -> list[RankedItem]:
    ensure_loaded()
    scores = _score_pairs(request.query, request.texts)
    ranked = sorted(
        range(len(request.texts)), key=lambda i: scores[i], reverse=True
    )
    top_n = request.top_n if request.top_n is not None else len(ranked)
    return [RankedItem(index=i, score=scores[i]) for i in ranked[:top_n]]
