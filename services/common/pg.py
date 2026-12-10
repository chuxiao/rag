"""PG knowledge-layer client (design §3.8) — the single source of truth.

Interface consumed by later tasks (keep these signatures exactly):
    insert_document(*, source_uri, content_hash, ...) -> doc_id
    insert_chunks(doc_id, rows, *, version_id=None) -> list[chunk_id]
    mark_deleted(doc_id) -> list[chunk_id]
    active_chunks_by_doc(doc_id, at_ts) -> list[dict]

Transaction boundaries live inside the functions: psycopg_pool's
`pool.connection()` commits on clean exit and rolls back on exception, so a
batch that fails part-way never leaves a half-applied knowledge change.

Timestamps are unix seconds (BIGINT); documents.status: 1 = active,
0 = expired/deleted, 2 = pending_reindex (Task 6: PG truth written but a
Milvus target failed -> the reconcile job re-syncs it); chunks.status:
1 = active, 0 = expired/deleted.
"""

from __future__ import annotations

import atexit
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from services.common.settings import settings

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "docker" / "initdb" / "01-schema.sql"

_AUDIT_ACTOR = "system"

STATUS_DELETED = 0
STATUS_ACTIVE = 1
STATUS_PENDING_REINDEX = 2

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    """Process-wide connection pool, created lazily on first use.

    The pool registers an atexit close: without it, interpreter shutdown
    runs ConnectionPool.__del__ AFTER thread joins are disallowed, and every
    short-lived CLI process (ingest/reconcile/delete) dies with a scary
    "PythonFinalizationError: cannot join thread" traceback on top of its
    honest exit code. close() is idempotent, so re-registration or earlier
    explicit closes are safe."""
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            settings.PG_DSN,
            min_size=1,
            max_size=5,
            kwargs={"connect_timeout": 5},
            open=True,
        )
        atexit.register(_pool.close)
    return _pool


def ensure_schema(pool: ConnectionPool | None = None) -> None:
    """Apply docker/initdb/01-schema.sql idempotently (all IF NOT EXISTS).

    The initdb mount only runs on first container init; volumes created before
    the schema file existed (e.g. the Task 1 pg-data volume) need this re-apply.
    """
    target = pool if pool is not None else get_pool()
    with target.connection() as conn:
        conn.execute(_SCHEMA_PATH.read_text(encoding="utf-8"))


def _now() -> int:
    return int(time.time())


def _latest_version_id(doc_id: int, conn) -> int:
    row = conn.execute(
        "SELECT id FROM document_versions WHERE doc_id = %s "
        "ORDER BY version DESC LIMIT 1",
        (doc_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"document {doc_id} has no knowledge version")
    return row[0]


def _open_new_version_on_conn(
    conn,
    doc_id: int,
    *,
    effective_at: int,
    approved_by: str | None,
    evidence_refs: Sequence[str] | None,
) -> int:
    """Version-switch core shared by insert_document_version and
    insert_version_with_chunks: close the open version row and its still-open
    chunks, then open max(version) + 1. Returns the new version row id."""
    conn.execute(
        "UPDATE chunks SET expired_at = %s "
        "WHERE doc_id = %s AND version_id IN "
        "  (SELECT id FROM document_versions "
        "   WHERE doc_id = %s AND expired_at IS NULL) "
        "  AND (expired_at IS NULL OR expired_at > %s)",
        (effective_at, doc_id, doc_id, effective_at),
    )
    conn.execute(
        "UPDATE document_versions SET expired_at = %s "
        "WHERE doc_id = %s AND expired_at IS NULL",
        (effective_at, doc_id),
    )
    return conn.execute(
        "INSERT INTO document_versions "
        "  (doc_id, version, effective_at, approved_by, evidence_refs) "
        "SELECT %s, COALESCE(MAX(version), 0) + 1, %s, %s, %s "
        "FROM document_versions WHERE doc_id = %s RETURNING id",
        (doc_id, effective_at, approved_by, list(evidence_refs or []), doc_id),
    ).fetchone()[0]


def _insert_chunks_on_conn(
    conn,
    doc_id: int,
    rows: Sequence[Mapping[str, Any]],
    version_id: int,
    inserted_at: int,
) -> list[int]:
    """Chunk-insert core shared by insert_chunks and the *_with_chunks
    helpers. (seq, text, meta, acl_labels, acl_domain, effective_at,
    expired_at, status) per row; runs inside the caller's transaction."""
    params = [
        (
            row["seq"],
            row["text"],
            Jsonb(row.get("meta", {})),
            list(row.get("acl_labels", [])),
            row.get("acl_domain", ""),
            row.get("effective_at", inserted_at),
            row.get("expired_at"),
            row.get("status", 1),
        )
        for row in rows
    ]
    cur = conn.cursor()
    return [
        cur.execute(
            "INSERT INTO chunks (doc_id, version_id, seq, text, meta_jsonb,"
            " acl_labels, acl_domain, effective_at, expired_at, status)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (doc_id, version_id, *p),
        ).fetchone()[0]
        for p in params
    ]


def insert_document(
    *,
    source_uri: str,
    content_hash: str,
    effective_at: int | None = None,
    approved_by: str | None = None,
    evidence_refs: Sequence[str] | None = None,
) -> int:
    """Create a document plus its initial knowledge version (v1) in one
    transaction. Returns the document id."""
    eff = _now() if effective_at is None else effective_at
    with get_pool().connection() as conn:
        doc_id = conn.execute(
            "INSERT INTO documents (source_uri, content_hash) VALUES (%s, %s) "
            "RETURNING id",
            (source_uri, content_hash),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO document_versions "
            "  (doc_id, version, effective_at, approved_by, evidence_refs) "
            "VALUES (%s, 1, %s, %s, %s)",
            (doc_id, eff, approved_by, list(evidence_refs or [])),
        )
    return doc_id


def insert_document_version(
    doc_id: int,
    *,
    effective_at: int,
    approved_by: str | None = None,
    evidence_refs: Sequence[str] | None = None,
) -> int:
    """Version switch in one transaction: close the currently open version row
    and its still-open chunks (expired_at = <effective_at>), then open the
    next version (max(version) + 1). Returns the new document_versions row id.

    Keeps "state at T" single-valued — at any T exactly one version per seq is
    inside its [effective_at, expired_at) window — so downstream consumers
    (Milvus rebuild, reconcile) need no compensation logic.
    """
    with get_pool().connection() as conn:
        # Close first: the subquery must still see the old version as open
        # (the new version row does not exist yet). The expired_at guard
        # never extends a window that already closed earlier — that would
        # resurrect already-expired content between the two timestamps.
        return _open_new_version_on_conn(
            conn,
            doc_id,
            effective_at=effective_at,
            approved_by=approved_by,
            evidence_refs=evidence_refs,
        )


def insert_chunks(
    doc_id: int,
    rows: Sequence[Mapping[str, Any]],
    *,
    version_id: int | None = None,
) -> list[int]:
    """Insert chunk rows for one document version in a single transaction.

    Each row maps `seq` and `text` (required) plus optional `meta` (JSONB),
    `acl_labels`, `acl_domain`, `effective_at` (default now), `expired_at`
    (default NULL = open-ended) and `status` (default 1). `version_id`
    defaults to the document's latest version. Returns the chunk ids in row
    order; any failure rolls the whole batch back.
    """
    if not rows:
        return []
    inserted_at = _now()
    with get_pool().connection() as conn:
        if version_id is None:
            version_id = _latest_version_id(doc_id, conn)
        return _insert_chunks_on_conn(conn, doc_id, rows, version_id, inserted_at)


def find_document_by_hash(content_hash: str) -> int | None:
    """Idempotency lookup (Task 6 ruling 7): the documents table carries no
    unique constraint on content_hash yet (deferred minor), so the ingest
    pipeline enforces dedupe here. Stable on duplicates: lowest id wins."""
    with get_pool().connection() as conn:
        row = conn.execute(
            "SELECT id FROM documents WHERE content_hash = %s ORDER BY id LIMIT 1",
            (content_hash,),
        ).fetchone()
    return row[0] if row else None


def find_document_by_uri(source_uri: str) -> int | None:
    """Latest documents row for a source_uri — used to switch to a new
    knowledge version when the same source re-ingests with changed content."""
    with get_pool().connection() as conn:
        row = conn.execute(
            "SELECT id FROM documents WHERE source_uri = %s ORDER BY id DESC LIMIT 1",
            (source_uri,),
        ).fetchone()
    return row[0] if row else None


def insert_document_with_chunks(
    *,
    source_uri: str,
    content_hash: str,
    rows: Sequence[Mapping[str, Any]],
    effective_at: int | None = None,
    approved_by: str | None = None,
    evidence_refs: Sequence[str] | None = None,
) -> tuple[int, int, list[int]]:
    """Task 6 first-ingest write, ATOMIC: documents row + v1 + all chunk rows
    in one transaction ("writer 事务写 PG" — a half-written document must
    never exist as PG truth). Returns (doc_id, version_id, chunk_ids)."""
    if not rows:
        raise ValueError("refusing to create a document with zero chunk rows")
    eff = _now() if effective_at is None else effective_at
    with get_pool().connection() as conn:
        doc_id = conn.execute(
            "INSERT INTO documents (source_uri, content_hash) VALUES (%s, %s) "
            "RETURNING id",
            (source_uri, content_hash),
        ).fetchone()[0]
        version_id = conn.execute(
            "INSERT INTO document_versions "
            "  (doc_id, version, effective_at, approved_by, evidence_refs) "
            "VALUES (%s, 1, %s, %s, %s) RETURNING id",
            (doc_id, eff, approved_by, list(evidence_refs or [])),
        ).fetchone()[0]
        chunk_ids = _insert_chunks_on_conn(conn, doc_id, rows, version_id, eff)
    return doc_id, version_id, chunk_ids


def insert_version_with_chunks(
    doc_id: int,
    *,
    rows: Sequence[Mapping[str, Any]],
    effective_at: int | None = None,
    approved_by: str | None = None,
    evidence_refs: Sequence[str] | None = None,
) -> tuple[int, list[int]]:
    """Task 6 version-switch write, ATOMIC: close the open version/chunks,
    open the next version and insert the new chunk rows in one transaction.
    Returns (version_id, chunk_ids)."""
    if not rows:
        raise ValueError("refusing to open a version with zero chunk rows")
    eff = _now() if effective_at is None else effective_at
    with get_pool().connection() as conn:
        version_id = _open_new_version_on_conn(
            conn,
            doc_id,
            effective_at=eff,
            approved_by=approved_by,
            evidence_refs=evidence_refs,
        )
        chunk_ids = _insert_chunks_on_conn(conn, doc_id, rows, version_id, eff)
    return version_id, chunk_ids


def set_open_version_evidence(doc_id: int, evidence_refs: Sequence[str]) -> None:
    """Record the MinIO evidence keys on the document's still-open version row
    (called right after upload; the open row is the version the writer just
    created, and the keys are version-scoped {doc_id}/{version_id}/...)."""
    with get_pool().connection() as conn:
        conn.execute(
            "UPDATE document_versions SET evidence_refs = %s "
            "WHERE doc_id = %s AND expired_at IS NULL",
            (list(evidence_refs), doc_id),
        )


def mark_pending_reindex(doc_id: int, reason: str = "") -> None:
    """Flip documents.status 1 -> 2 (pending_reindex) after a Milvus target
    write failed: PG remains the source of truth, the reconcile job re-syncs
    the vector store. The audit row carries operation metadata only (R4)."""
    with get_pool().connection() as conn:
        conn.execute(
            "UPDATE documents SET status = %s WHERE id = %s AND status = %s",
            (STATUS_PENDING_REINDEX, doc_id, STATUS_ACTIVE),
        )
        conn.execute(
            "INSERT INTO audit_log (actor, action, target, evidence) "
            "VALUES (%s, %s, %s, %s)",
            (_AUDIT_ACTOR, "document.pending_reindex", str(doc_id), Jsonb({"reason": reason})),
        )


def mark_deleted(doc_id: int) -> list[int]:
    """Soft-delete a document: flip status 1 -> 0 on the document and its
    chunks in one transaction, record an audit row (operation metadata only —
    never content fragments, R4). Returns the ids of the chunks it flipped.
    """
    with get_pool().connection() as conn:
        if conn.execute(
            "SELECT 1 FROM documents WHERE id = %s", (doc_id,)
        ).fetchone() is None:
            return []
        flipped = [
            row[0]
            for row in conn.execute(
                "UPDATE chunks SET status = 0 WHERE doc_id = %s AND status = 1 "
                "RETURNING id",
                (doc_id,),
            ).fetchall()
        ]
        conn.execute(
            "UPDATE documents SET status = 0 WHERE id = %s", (doc_id,)
        )
        conn.execute(
            "INSERT INTO audit_log (actor, action, target, evidence) "
            "VALUES (%s, %s, %s, %s)",
            (
                _AUDIT_ACTOR,
                "document.delete",
                str(doc_id),
                Jsonb({"chunk_ids": flipped}),
            ),
        )
    return flipped


def active_chunk_ids() -> set[int]:
    """Task 9 reconcile baseline: every chunk id whose status is still 1.

    "Active" here means NOT soft-deleted — window-closed chunks (expired_at
    <= now, closed by a version switch) deliberately STAY in this set:
    reconcile must keep them (class 2 syncs their Milvus expired_at) instead
    of purging them as orphans, because history queryability by date lives in
    Milvus too.
    """
    with get_pool().connection() as conn:
        rows = conn.execute("SELECT id FROM chunks WHERE status = 1").fetchall()
    return {row[0] for row in rows}


def expired_chunk_windows(now_ts: int) -> dict[int, int]:
    """Task 9 class-2 candidates: still-active chunks whose time window has
    already closed, {chunk_id: expired_at}. These rows must stay queryable in
    Milvus carrying the PG expired_at value — reconcile upserts that value
    into any Milvus row of theirs that still carries NULL."""
    with get_pool().connection() as conn:
        rows = conn.execute(
            "SELECT id, expired_at FROM chunks "
            "WHERE status = 1 AND expired_at IS NOT NULL AND expired_at <= %s",
            (now_ts,),
        ).fetchall()
    return {row[0]: row[1] for row in rows}


def write_audit(*, actor: str, action: str, target: str, evidence: Mapping[str, Any]) -> None:
    """Audit row with an explicit actor: the admin/reconcile layer records its
    own operations (actor="admin_cli" / "reconcile") next to the "system" rows
    the pg writers emit. Operation metadata only — never content fragments (R4)."""
    with get_pool().connection() as conn:
        conn.execute(
            "INSERT INTO audit_log (actor, action, target, evidence) "
            "VALUES (%s, %s, %s, %s)",
            (actor, action, target, Jsonb(dict(evidence))),
        )


def active_chunks_by_doc(doc_id: int, at_ts: int) -> list[dict]:
    """Read the document's knowledge state at unix-second timestamp `at_ts`:
    chunks with status = 1, effective_at <= at_ts and not yet expired
    (expired_at IS NULL or > at_ts), ordered by seq."""
    sql = (
        "SELECT id, doc_id, version_id, seq, text, meta_jsonb, acl_labels,"
        " acl_domain, effective_at, expired_at, status"
        " FROM chunks"
        " WHERE doc_id = %s AND status = 1"
        "   AND effective_at <= %s"
        "   AND (expired_at IS NULL OR expired_at > %s)"
        " ORDER BY seq"
    )
    with get_pool().connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(sql, (doc_id, at_ts, at_ts)).fetchall()
