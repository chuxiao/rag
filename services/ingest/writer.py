"""Ingest writer (Task 6): parse -> chunk -> prefix -> embed -> dual write.

Pipeline per file, with per-stage wall-clock timings collected for the CLI
report (parse / chunk / prefix / embed / pg / minio / milvus):

1. IDEMPOTENCY GATE (ruling 7): sha256(file bytes) -> documents lookup BEFORE
   any parsing — a known hash resolves to the existing doc_id and skips the
   pipeline (a re-run pays one read + hash per file, no Docling pass). The
   documents table has no unique constraint on content_hash (deferred minor),
   so dedupe is enforced here in the application layer.
2. FORMAT ROUTER (parse.py, fail-closed): unknown extension -> reject BEFORE
   anything is written anywhere.
3. CHUNK + CONTEXTUAL PREFIX (ruling 6): tier ① one Ollama call per document;
   tier ② (design §3.3) per-chunk calls ONLY for heuristically flagged chunks
   (short / anaphora / cross-reference, ~10%) — tier ② stacks after tier ①
   (compose_final_text). The final text feeds BOTH the embedding input and
   the stored text — PG text, Milvus text and the embedding input all carry
   the SAME final text (single source of truth). The raw prefix-less chunk
   text is NOT kept (YAGNI per ruling 9). Already-ingested documents hit the
   content-hash gate and never gain tier-② prefixes — prefix changes are a
   re-index concern (R8 family), not a migration.
4. PG TRUTH FIRST, atomically (ruling 3): documents + v1 + all chunks in one
   transaction (insert_document_with_chunks). A version switch (same
   source_uri re-ingested with changed content) gets
   insert_version_with_chunks — same atomicity.
5. MINIO EVIDENCE (ruling 8): original bytes + parsed markdown under
   rag-evidence/{doc_id}/{version_id}/...; keys recorded in
   document_versions.evidence_refs. The version_id segment (final-review fix)
   keeps a version switch from overwriting the previous version's evidence
   objects while its refs still point at those keys. A MinIO failure is
   logged and skipped (R2: degradation must not block).
6. MILVUS TARGETS (ruling 5): one insert loop over MILVUS_TARGETS
   (default: the single settings.MILVUS_URI). Any target failure flips the
   document to status=2 pending_reindex (pg.mark_pending_reindex) and the
   batch continues — Milvus is derived state, PG stays truthful.
"""

from __future__ import annotations

import hashlib
import io
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import httpx

from services.common import pg
from services.common.chunking import DocMeta, chunk_document
from services.common.milvus import COLLECTION, DENSE_DIM, ensure_collection
from services.common.settings import milvus_targets, settings
from services.ingest.contextualize import (
    compose_final_text,
    flag_risky,
    make_chunk_prefixes,
    make_prefix,
    pick_title,
)
from services.ingest.parse import UnknownFormatError, parse_file

logger = logging.getLogger(__name__)

EVIDENCE_BUCKET = "rag-evidence"
EMBED_BATCH = 32  # per-call batch pinned by the brief
EMBED_TIMEOUT_S = 120.0

STATUS_CREATED = "created"
STATUS_UPDATED = "updated"
STATUS_SKIPPED = "skipped"
STATUS_PENDING_REINDEX = "pending_reindex"
STATUS_EMPTY = "empty"

_milvus_clients: dict[str, Any] = {}
_bucket_ready = False


def blocks_to_markdown(blocks: Sequence[Any]) -> str:
    """Render parsed Blocks back to markdown — the {doc_id}/{version_id}/
    parsed.md object stored in MinIO (ruling 8: the parsed artifact is
    evidence)."""
    parts: list[str] = []
    for b in blocks:
        if b.type == "heading":
            parts.append("#" * max(1, b.level or 1) + " " + b.text)
        elif b.type == "code":
            parts.append("```\n" + b.text + "\n```")
        else:  # para / table: table text is already pipe-markdown
            parts.append(b.text)
    return "\n\n".join(parts).strip() + "\n"


@dataclass
class IngestResult:
    """Outcome of one ingest_file call (timings in seconds)."""

    doc_id: int
    source_uri: str
    status: str  # created | updated | skipped | pending_reindex | empty
    n_chunks: int
    prefix: str
    timings: dict[str, float] = field(default_factory=dict)
    targets_failed: list[str] = field(default_factory=list)
    n_chunk_prefixed: int = 0  # tier-② chunks that got their own prefix
    n_chunk_flagged: int = 0  # tier-② candidates the heuristics selected


# --------------------------------------------------------------------------- #
# Infra handles (process-wide singletons)
# --------------------------------------------------------------------------- #


def ensure_milvus_targets(targets: Sequence[str] | None = None) -> list[str]:
    """Writer startup: make sure chunks_v1 exists on EVERY target (ruling 5)."""
    targets = list(targets) if targets is not None else milvus_targets()
    for uri in targets:
        ensure_collection(uri)
    return targets


def _milvus_client(uri: str):
    from pymilvus import MilvusClient

    if uri not in _milvus_clients:
        _milvus_clients[uri] = MilvusClient(uri=uri, timeout=60.0)
    return _milvus_clients[uri]


def _minio_client():
    from minio import Minio

    return Minio(
        settings.MINIO_ENDPOINT,
        access_key=settings.MINIO_ACCESS_KEY,
        secret_key=settings.MINIO_SECRET_KEY,
        secure=settings.MINIO_SECURE,
    )


def _store_evidence(
    doc_id: int, version_id: int, ext: str, raw: bytes, parsed_md: str
) -> list[str]:
    """Upload original bytes + parsed markdown; returns the object keys.

    Keys are version-scoped ({doc_id}/{version_id}/...) so a version switch
    (same source_uri, changed content) never overwrites the previous version's
    evidence objects — document_versions.evidence_refs of EVERY version must
    keep pointing at live objects (final-review Important #4). No migration of
    legacy doc_id-only keys: no real data exists yet (samples only)."""
    global _bucket_ready
    client = _minio_client()
    if not _bucket_ready:
        if not client.bucket_exists(EVIDENCE_BUCKET):
            client.make_bucket(EVIDENCE_BUCKET)
        _bucket_ready = True
    original_key = f"{doc_id}/{version_id}/original{ext}"
    parsed_key = f"{doc_id}/{version_id}/parsed.md"
    md_bytes = parsed_md.encode("utf-8")
    client.put_object(
        EVIDENCE_BUCKET, original_key, io.BytesIO(raw), length=len(raw),
        content_type="application/octet-stream",
    )
    client.put_object(
        EVIDENCE_BUCKET, parsed_key, io.BytesIO(md_bytes), length=len(md_bytes),
        content_type="text/markdown",
    )
    return [original_key, parsed_key]


# --------------------------------------------------------------------------- #
# Embedding (embed-svc /embed, batch 32)
# --------------------------------------------------------------------------- #


def embed_texts(texts: Sequence[str], *, batch_size: int = EMBED_BATCH) -> list[list[float]]:
    """Batch texts through embed-svc /embed (512-dim, L2-normalized)."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        with httpx.Client(trust_env=False, timeout=EMBED_TIMEOUT_S) as client:
            # trust_env=False: system proxy settings hijack localhost calls.
            response = client.post(f"{settings.EMBED_SVC_BASE}/embed", json={"texts": batch})
        response.raise_for_status()
        data = response.json()["vectors"]
        if len(data) != len(batch):
            raise RuntimeError(f"/embed returned {len(data)} vectors for {len(batch)} texts")
        vectors.extend(data)
    if vectors and len(vectors[0]) != DENSE_DIM:
        raise RuntimeError(f"/embed dim {len(vectors[0])} != collection dim {DENSE_DIM}")
    return vectors


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #


def ingest_file(
    path: Path | str,
    *,
    acl_domain: str = "",
    acl_labels: Sequence[str] | None = None,
    approved_by: str | None = None,
    source_uri: str | None = None,
    effective_at: int | None = None,
    expired_at: int | None = None,
) -> IngestResult:
    """Ingest one file end-to-end; returns an IngestResult.

    `expired_at` (unix seconds; default None = open-ended current version,
    ruling 4) seeds the chunk window on BOTH the PG truth and the Milvus
    derived row — Task 7's retrieval tests use it to write pre-expired rows
    without desyncing PG from Milvus.

    Raises UnknownFormatError for unsupported extensions (fail-closed ruling:
    nothing is written anywhere). Other unexpected errors propagate — the
    batch driver (ingest_batch) isolates per-file failures.
    """
    path = Path(path)
    timings: dict[str, float] = {}
    raw = path.read_bytes()
    ext = path.suffix.lower()
    src = source_uri or str(path.resolve())
    content_hash = hashlib.sha256(raw).hexdigest()

    # Idempotency gate BEFORE any parsing: a re-run over the same corpus pays
    # one read + hash per file, no Docling pass (10w-scale re-ingest cost).
    existing = pg.find_document_by_hash(content_hash)
    if existing is not None:
        logger.info("ingest skip (duplicate content_hash): %s -> doc %s", path.name, existing)
        return IngestResult(existing, src, STATUS_SKIPPED, 0, "", timings, [])

    _t = time.perf_counter()
    blocks = parse_file(path)
    timings["parse"] = time.perf_counter() - _t

    # Ruling 2: acl_domain '' -> 'public'; dev default labels ['public'].
    domain = acl_domain or "public"
    labels = list(acl_labels) if acl_labels else ["public"]
    eff = effective_at if effective_at is not None else int(time.time())

    _t = time.perf_counter()
    chunks = chunk_document(blocks, DocMeta(doc_id=src, language="zh"))
    timings["chunk"] = time.perf_counter() - _t
    if not chunks:
        logger.warning("ingest produced no chunks for %s — nothing written", path.name)
        return IngestResult(0, src, STATUS_EMPTY, 0, "", timings, [])

    _t = time.perf_counter()
    title = pick_title(blocks, path.stem)
    doc_body = "\n\n".join(b.text for b in blocks)
    prefix = make_prefix(doc_body, doc_title=title)
    timings["prefix"] = time.perf_counter() - _t

    _t = time.perf_counter()
    n_flagged = sum(1 for c in chunks if flag_risky(c))
    chunk_prefixes = make_chunk_prefixes(chunks, doc_title=title, doc_excerpt=doc_body)
    timings["chunk_prefix"] = time.perf_counter() - _t
    final_texts = [compose_final_text(prefix, cp, c.text) for c, cp in zip(chunks, chunk_prefixes)]
    n_prefixed = sum(1 for cp in chunk_prefixes if cp)

    _t = time.perf_counter()
    vectors = embed_texts(final_texts)
    timings["embed"] = time.perf_counter() - _t

    rows = [
        {
            "seq": chunk.seq,
            "text": text,
            "meta": {
                "kind": chunk.kind,
                "heading_path": chunk.heading_path,
                "low_confidence": chunk.low_confidence,
            },
            "acl_labels": labels,
            "acl_domain": domain,
            "effective_at": eff,
            "expired_at": expired_at,  # None = open-ended current version (ruling 4)
            "status": 1,
        }
        for chunk, text in zip(chunks, final_texts)
    ]

    _t = time.perf_counter()
    uri_doc = pg.find_document_by_uri(src)
    if uri_doc is None:
        doc_id, version_id, chunk_ids = pg.insert_document_with_chunks(
            source_uri=src,
            content_hash=content_hash,
            rows=rows,
            effective_at=eff,
            approved_by=approved_by,
        )
        status = STATUS_CREATED
    else:
        doc_id = uri_doc
        version_id, chunk_ids = pg.insert_version_with_chunks(
            doc_id,
            rows=rows,
            effective_at=eff,
            approved_by=approved_by,
        )
        status = STATUS_UPDATED
    timings["pg"] = time.perf_counter() - _t

    _t = time.perf_counter()
    try:
        evidence_keys = _store_evidence(
            doc_id, version_id, ext, raw, blocks_to_markdown(blocks)
        )
        pg.set_open_version_evidence(doc_id, evidence_keys)
    except Exception as exc:  # evidence upload degrades, never blocks (R2)
        logger.warning("evidence upload failed for doc %s: %s", doc_id, exc)
    timings["minio"] = time.perf_counter() - _t

    milvus_rows = [
        {
            "id": chunk_id,
            "text": text,
            "dense": vector,
            "doc_id": doc_id,
            "version_id": version_id,
            "acl_labels": labels,
            "acl_domain": domain,
            "effective_at": eff,
            "expired_at": expired_at,
            "status": 1,
        }
        for chunk_id, text, vector in zip(chunk_ids, final_texts, vectors)
    ]
    targets_failed: list[str] = []
    _t = time.perf_counter()
    for uri in milvus_targets():
        try:
            _milvus_client(uri).insert(collection_name=COLLECTION, data=milvus_rows)
        except Exception as exc:
            logger.error("milvus write to %s failed for doc %s: %s", uri, doc_id, exc)
            targets_failed.append(uri)
    timings["milvus"] = time.perf_counter() - _t

    if targets_failed:
        reason = f"milvus targets failed: {', '.join(targets_failed)}"
        pg.mark_pending_reindex(doc_id, reason=reason)
        status = STATUS_PENDING_REINDEX

    logger.info(
        "ingested %s -> doc %s status=%s chunks=%d prefix_chars=%d chunk_flagged=%d chunk_prefixed=%d",
        path.name, doc_id, status, len(chunks), len(prefix), n_flagged, n_prefixed,
    )
    return IngestResult(
        doc_id, src, status, len(chunks), prefix, timings, targets_failed, n_prefixed, n_flagged
    )


def ingest_batch(
    paths: Sequence[Path | str],
    **kwargs: Any,
) -> dict[str, Any]:
    """Drive ingest_file over a list of paths, isolating per-file failures.

    Unknown extensions are expected rejections (ruling 1); any other error is
    logged with its traceback and the batch continues. Returns aggregate stats
    with per-stage timing totals.
    """
    results: list[IngestResult] = []
    failures: list[tuple[str, str]] = []
    for path in paths:
        try:
            results.append(ingest_file(path, **kwargs))
        except UnknownFormatError as exc:
            logger.warning("ingest rejected %s: %s", path, exc)
            failures.append((str(path), f"rejected: {exc}"))
        except Exception as exc:
            logger.exception("ingest failed for %s", path)
            failures.append((str(path), f"{type(exc).__name__}: {exc}"))

    counts = Counter(r.status for r in results)
    timings: dict[str, float] = {}
    for result in results:
        for stage, seconds in result.timings.items():
            timings[stage] = timings.get(stage, 0.0) + seconds
    return {
        "docs": results,
        "counts": dict(counts),
        "failures": failures,
        "timings": timings,
        "chunks_written": sum(r.n_chunks for r in results),
        "chunks_prefixed": sum(r.n_chunk_prefixed for r in results),
        "chunks_flagged": sum(r.n_chunk_flagged for r in results),
    }
