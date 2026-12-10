"""Retrieval core (Task 7): hybrid dense+BM25 -> server-side RRF -> ACL
pushdown -> cross-encoder rerank with timeout degradation.

Controller rulings baked into this module:

1. ONE filter builder (the T3 review's load-bearing ruling): Milvus treats
   NULL comparisons as non-matching, so a plain `expired_at > T` filter
   SILENTLY DROPS every current-version row (expired_at NULL). Every Milvus
   search in this codebase goes through build_time_filter(), which emits
       (status == 1) && (effective_at <= T) && ((expired_at IS NULL) || (T < expired_at))
   with T = int(time.time()). No raw filter strings anywhere else.

2. fail-closed ACL (ruling 2): empty user_groups returns [] BEFORE any embed
   or Milvus work; the group filter (array_contains_any over acl_labels) is
   pushed down INTO the search requests — pre-filter, never post-filter.

3. RRF k=60 (ruling 3): pymilvus 3.0.4 `MilvusClient.hybrid_search` +
   `RRFRanker(k=60)` verified clean against the live Milvus 2.6.0 stack
   (~50ms for both paths), so the native path is used and no application-layer
   fusion fallback exists. Both paths fetch top-50 (FETCH_PER_PATH) and the
   server fuses them; the sparse path sends the raw query TEXT — the BM25
   Function tokenizes server-side (the client never computes sparse vectors).

4. Rerank timeout degradation (ruling 4 / R10): /rerank runs over at most
   `rerank_candidates` (default from settings.RERANK_CANDIDATES / env
   RERANK_CANDIDATES = 20 — the CPU budget from docs/notes/baseline.md,
   ~2.3s upper bound) with settings.RERANK_TIMEOUT_S (env RERANK_TIMEOUT_S,
   default 1.5). On timeout/exception the response falls back to the fused RRF
   order, module-level `degradation_count` increments and a warning is logged.
   RetrievalResult.degraded makes the fallback distinguishable for callers.

Score semantics: non-degraded `score` is the cross-encoder score (sigmoid,
0..1); degraded `score` is the Milvus RRF fused score ("distance"). They are
NOT comparable across runs — consumers must not threshold across both modes.

Retrieval reads settings.MILVUS_URI (the single local instance); fan-out over
MILVUS_TARGETS is a writer/reconcile concern, out of Task 7 scope.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Sequence

import httpx
from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker

from services.common.milvus import COLLECTION
from services.common.settings import settings
from services.ingest.writer import embed_texts

logger = logging.getLogger(__name__)

FETCH_PER_PATH = 50  # ruling 3: top-50 dense + top-50 sparse per path
RRF_K = 60  # ruling 3: fusion constant, pinned by the plan
HYBRID_EF = 64  # HNSW search ef; >= FETCH_PER_PATH so top-50 recall is reachable

# R10 in-process metric: how many responses fell back to RRF order this process.
degradation_count = 0

_client: MilvusClient | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """One evidence chunk handed to generation (Task 8 consumes this)."""

    id: int
    doc_id: int
    text: str
    score: float
    acl_domain: str


@dataclass
class RetrievalResult:
    """retrieve() outcome — degraded=True means the rerank fallback ran."""

    chunks: list[RetrievedChunk]
    degraded: bool = False
    timings: dict[str, float] = field(default_factory=dict)  # embed / milvus / rerank, seconds


def build_time_filter(ts: int | None = None) -> str:
    """THE knowledge-visibility filter (ruling 1). See module docstring."""
    ts = int(time.time()) if ts is None else int(ts)
    return (
        f"(status == 1) && (effective_at <= {ts}) && "
        f"((expired_at IS NULL) || ({ts} < expired_at))"
    )


def acl_filter(groups: Sequence[str]) -> str:
    """ACL pushdown expression over the acl_labels array. Quotes and backslashes
    in group names are escaped — the string lands in a Milvus expression, so an
    unescaped label would be an injection vector."""
    quoted = ", ".join(
        '"' + g.replace("\\", "\\\\").replace('"', '\\"') + '"' for g in groups
    )
    return f"array_contains_any(acl_labels, [{quoted}])"


def _get_client() -> MilvusClient:
    """Process-wide Milvus connection (created lazily, reused across calls)."""
    global _client
    if _client is None:
        _client = MilvusClient(uri=settings.MILVUS_URI, timeout=30.0)
    return _client


def _hybrid_search(
    client: MilvusClient,
    query: str,
    query_vec: Sequence[float],
    expr: str,
    *,
    limit: int,
) -> list[dict]:
    """One dual-path search fused server-side by RRFRanker(k=60). `expr` rides
    on BOTH requests (pre-filter). Returns the fused hit dicts, best first."""
    reqs = [
        AnnSearchRequest(
            data=[list(query_vec)],
            anns_field="dense",
            param={"metric_type": "COSINE", "params": {"ef": HYBRID_EF}},
            limit=FETCH_PER_PATH,
            filter=expr,
        ),
        AnnSearchRequest(
            data=[query],  # raw text: Milvus 2.6 BM25 Function embeds it server-side
            anns_field="sparse",
            param={"metric_type": "BM25"},
            limit=FETCH_PER_PATH,
            filter=expr,
        ),
    ]
    response = client.hybrid_search(
        COLLECTION,
        reqs,
        ranker=RRFRanker(k=RRF_K),
        limit=limit,
        output_fields=["id", "doc_id", "text", "acl_domain"],
    )
    return list(response[0]) if response else []


def _embed_query(query: str) -> list[float]:
    """Dense query vector: single text through embed-svc /embed (batch of 1).
    Reuses the writer's embed client (proxy-hardened, dim-validated) — the
    shared-client discipline of ruling 5, applied to /embed."""
    return embed_texts([query])[0]


def _rerank(query: str, texts: list[str], *, timeout: float) -> list[tuple[int, float]]:
    """rerank-svc /rerank; returns [(candidate_index, score)] best first.
    top_n is ALWAYS explicit: the endpoint default scores-and-returns every
    candidate, which on CPU would blow the latency budget."""
    with httpx.Client(trust_env=False, timeout=timeout) as client:
        response = client.post(
            f"{settings.RERANK_SVC_BASE}/rerank",
            json={"query": query, "texts": texts, "top_n": len(texts)},
        )
    response.raise_for_status()
    return [(int(item["index"]), float(item["score"])) for item in response.json()]


def _to_chunk(hit: dict, score: float) -> RetrievedChunk:
    entity = hit.get("entity", {})
    return RetrievedChunk(
        id=int(hit["id"]),
        doc_id=int(entity.get("doc_id", 0)),
        text=entity.get("text", ""),
        score=float(score),
        acl_domain=entity.get("acl_domain", ""),
    )


def retrieve(
    query: str,
    user_groups: list[str],
    top_k: int = 5,
    rerank_candidates: int | None = None,
) -> RetrievalResult:
    """Hybrid retrieval for one query under one ACL identity.

    Empty user_groups returns an empty result WITHOUT touching embed or Milvus
    (fail-closed, ruling 2). rerank_candidates <= 0 skips the rerank stage and
    returns the fused RRF order (not flagged degraded — rerank was not asked
    for).

    rerank_candidates=None (the default) reads the budget from
    settings.RERANK_CANDIDATES (env RERANK_CANDIDATES, default 20 — the CPU
    budget from docs/notes/baseline.md), so the budget is env-tunable like
    RERANK_TIMEOUT_S. top_k is applied after rerank. rerank_candidates is a
    HARD budget: the rerank call receives at most that many candidates, and a
    successful rerank returns at most min(top_k, rerank_candidates) entries —
    candidates beyond the budget are dropped, never padded with raw RRF scores
    (that would mix two score scales in one ranked list). The degraded
    fallback and the rerank-skip path are NOT budget-capped: they cost no
    rerank work and honor top_k fully.
    """
    timings: dict[str, float] = {}
    groups = [g for g in user_groups if g]
    if not groups:  # ruling 2: fail-closed before ANY work
        return RetrievalResult([], False, timings)

    budget = rerank_candidates if rerank_candidates is not None else settings.RERANK_CANDIDATES

    _t = time.perf_counter()
    query_vec = _embed_query(query)
    timings["embed"] = time.perf_counter() - _t

    expr = f"{build_time_filter()} && {acl_filter(groups)}"

    _t = time.perf_counter()
    # Fused depth is independent of the rerank budget: budget<=0 still needs
    # top_k results, and limit=0 is illegal for hybrid_search.
    fused = _hybrid_search(
        _get_client(), query, query_vec, expr,
        limit=max(budget, top_k),
    )
    timings["milvus"] = time.perf_counter() - _t

    if not fused or budget <= 0:
        chunks = [_to_chunk(hit, hit["distance"]) for hit in fused[:top_k]]
        return RetrievalResult(chunks, False, timings)

    texts = [hit["entity"]["text"] for hit in fused[:budget]]
    _t = time.perf_counter()
    try:
        ranked = _rerank(query, texts, timeout=settings.RERANK_TIMEOUT_S)
        chunks = [_to_chunk(fused[index], score) for index, score in ranked[:top_k]]
    except Exception as exc:  # R10: timeout / transport / shape error -> degrade
        global degradation_count
        degradation_count += 1
        timings["rerank"] = time.perf_counter() - _t
        logger.warning(
            "rerank degraded to RRF order after %.0fms (%s: %s)",
            timings["rerank"] * 1000, type(exc).__name__, exc,
        )
        chunks = [_to_chunk(hit, hit["distance"]) for hit in fused[:top_k]]
        return RetrievalResult(chunks, True, timings)
    timings["rerank"] = time.perf_counter() - _t

    return RetrievalResult(chunks, False, timings)
