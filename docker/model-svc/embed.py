"""/embed router: Qwen3-Embedding-0.6B with MRL truncation to 512 dims (CPU).

Recipe follows the official model card (transformers >= 4.51):
- tokenizer with padding_side="left";
- last-token pooling of the final hidden state;
- documents are embedded raw (no instruction), queries may carry an
  optional "instruction" rendered as 'Instruct: {i}\nQuery:{text}';
- MRL: keep the FIRST 512 dims, then L2-normalize (model card: user-defined
  output dims 32..1024). 512 matches chunks_v1 dense FLOAT_VECTOR (Task 3).
"""

import threading
from typing import Optional

import torch
import torch.nn.functional as F
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer

EMBED_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"  # pinned HF repo id
MRL_DIM = 512  # chunks_v1 dense dim; MRL = first-512 truncation + L2 norm
MAX_LENGTH = 2048  # chunk-side cap (chunks are ~512 tokens); model supports 32k
BATCH_SIZE = 16  # CPU memory-friendly forward batch

router = APIRouter()

_tokenizer = None
_model = None
_load_error: Optional[str] = None
_lock = threading.Lock()


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    instruction: str = ""  # query-side instruction; docs embed raw (official recipe)


class EmbedResponse(BaseModel):
    vectors: list[list[float]]


def is_loaded() -> bool:
    return _model is not None


def load_error() -> Optional[str]:
    return _load_error


def ensure_loaded() -> None:
    """Download + load once (HF mirror via HF_ENDPOINT; cache = /models/hf volume).

    Called from the startup warm-up thread and lazily by /embed; the lock makes
    both paths safe. A load failure is sticky (fast-fail with its reason)
    instead of re-entering a multi-GB download on every request.
    """
    global _tokenizer, _model, _load_error
    with _lock:
        if _model is not None:
            return
        if _load_error is not None:
            raise HTTPException(503, f"embed model unavailable: {_load_error}")
        try:
            _tokenizer = AutoTokenizer.from_pretrained(
                EMBED_MODEL_ID, padding_side="left"
            )
            _model = AutoModel.from_pretrained(EMBED_MODEL_ID, dtype=torch.float32)
            _model.eval()
        except Exception as exc:
            _load_error = f"{type(exc).__name__}: {exc}"
            _tokenizer = None
            _model = None
            raise HTTPException(503, f"embed model load failed: {_load_error}") from exc


def _last_token_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Official recipe: take the hidden state of the last real token."""
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    return last_hidden[torch.arange(last_hidden.shape[0]), sequence_lengths]


def _embed(texts: list[str], instruction: str) -> list[list[float]]:
    if instruction:
        texts = [f"Instruct: {instruction}\nQuery:{t}" for t in texts]
    vectors: list[list[float]] = []
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            enc = _tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            hidden = _model(**enc).last_hidden_state
            pooled = _last_token_pool(hidden, enc["attention_mask"])
            mrl = pooled[:, :MRL_DIM]  # MRL truncation: first 512 dims ...
            mrl = F.normalize(mrl, p=2, dim=1)  # ... then L2-normalize
            vectors.extend(mrl.to(torch.float32).tolist())
    return vectors


@router.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest) -> EmbedResponse:
    ensure_loaded()
    return EmbedResponse(vectors=_embed(request.texts, request.instruction))
