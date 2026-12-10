"""rag_api FastAPI shell (Task 8): POST /query = retrieve -> generate -> guard.

Response contract (plan Task 8 interface + controller rulings 2/4/5):

    200 {"answer": str, "citations": [{chunk_id, doc_id}], "degraded": bool,
         "warning": str | None}

    degraded=true means the response is NOT the clean full-quality path:
    - the citation guard flagged the answer after its one retry (ruling 2), or
    - retrieval itself degraded to RRF order (Task 7 rerank timeout) — one
      flag at the API boundary so callers don't have to know internal stages;
      `warning` names the cause.

    503 (Ollama unreachable / generation failed — 检索直出降级, design §4.4 L3
    shape): the retrieval result IS the answer, so it rides in the body and
    the service stays usable instead of rejecting:

    {"answer": null,
     "retrieval": {"chunks": [{id, doc_id, text, score, acl_domain}, ...],
                   "citations": [{chunk_id, doc_id}, ...]},   # rank order
     "degraded": true, "error": "..."}
    (retrieval-degraded scores here are the fused RRF scale — see retrieval.py
    score-semantics note.)

    Empty result set (fail-closed empty ACL view or nothing indexed): the
    answer is 信息不足 by definition — returned directly without spending a
    model call.

Multi-turn groundwork (ruling 5, NOT full multi-turn — that's Plan D): an
optional `history` list rides to the LLM verbatim after the system prompt;
no session storage, no query rewriting here.

The ChatClient comes from get_chat_client() so tests can substitute at that
single sanctioned boundary (dependency_overrides). The client is constructed
per request — it reads settings.OLLAMA_BASE lazily, which is what lets test
(c) monkeypatch the base URL to a dead port.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from services.common.ollama import ChatClient, OllamaClient
from services.rag_api.generation import (
    INSUFFICIENT_ANSWER,
    GenerationResult,
    generate_answer,
)
from services.rag_api.retrieval import RetrievalResult, RetrievedChunk, retrieve

app = FastAPI(
    title="rag_api",
    version="0.1.0",
    description="Core RAG query API: hybrid retrieval + cited generation (Task 8)",
)


class HistoryTurn(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    user_groups: list[str] = Field(default_factory=list)
    history: list[HistoryTurn] | None = None  # ruling 5: pass-through only


def get_chat_client() -> ChatClient:
    """The ChatClient dependency — the ONE seam tests may substitute."""
    return OllamaClient()


def _chunk_out(chunk: RetrievedChunk) -> dict:
    return {
        "id": chunk.id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "score": chunk.score,
        "acl_domain": chunk.acl_domain,
    }


def _citation_out(chunk: RetrievedChunk) -> dict:
    return {"chunk_id": chunk.id, "doc_id": chunk.doc_id}


def _retrieval_degradation(result: RetrievalResult) -> str | None:
    return "retrieval degraded to RRF order (rerank timeout)" if result.degraded else None


@app.post("/query", response_model=None)
def query(
    request: QueryRequest, chat: Annotated[ChatClient, Depends(get_chat_client)]
) -> dict | JSONResponse:
    result = retrieve(request.question, request.user_groups)

    if not result.chunks:
        # Empty ACL view / empty index: 信息不足 by definition (fail-closed,
        # ruling 2 of retrieval) — no model call to spend on a refusal.
        return {
            "answer": INSUFFICIENT_ANSWER,
            "citations": [],
            "degraded": False,
            "warning": "no accessible material for these user_groups",
        }

    history = [turn.model_dump() for turn in request.history or []]
    try:
        generation: GenerationResult = generate_answer(
            request.question, result.chunks, chat, history=history
        )
    except Exception as exc:  # Ollama transport/HTTP/shape errors -> 503 (ruling 4)
        return JSONResponse(
            status_code=503,
            content={
                "answer": None,
                "retrieval": {
                    "chunks": [_chunk_out(c) for c in result.chunks],
                    "citations": [_citation_out(c) for c in result.chunks],
                },
                "degraded": True,
                "error": f"generation unavailable: {type(exc).__name__}: {exc}",
            },
        )

    warning = generation.warning or _retrieval_degradation(result)
    return {
        "answer": generation.answer,
        "citations": generation.citations,
        "degraded": generation.degraded or result.degraded,
        "warning": warning,
    }


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "rag_api", "model": OllamaClient().model}
