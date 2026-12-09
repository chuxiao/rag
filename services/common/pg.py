"""PG knowledge-layer client (design §3.8) — the single source of truth.

Interface consumed by later tasks (keep these signatures exactly):
    insert_document(*, source_uri, content_hash, ...) -> doc_id
    insert_chunks(doc_id, rows, *, version_id=None) -> list[chunk_id]
    mark_deleted(doc_id) -> list[chunk_id]
    active_chunks_by_doc(doc_id, at_ts) -> list[dict]

Transaction boundaries live inside the functions: psycopg_pool's
`pool.connection()` commits on clean exit and rolls back on exception, so a
batch that fails part-way never leaves a half-applied knowledge change.

Timestamps are unix seconds (BIGINT); status: 1 = active, 0 = expired/deleted.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from services.common.settings import settings

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "docker" / "initdb" / "01-schema.sql"

_AUDIT_ACTOR = "system"

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    """Process-wide connection pool, created lazily on first use."""
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            settings.PG_DSN,
            min_size=1,
            max_size=5,
            kwargs={"connect_timeout": 5},
            open=True,
        )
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
    # (seq, text, meta, acl_labels, acl_domain, effective_at, expired_at, status)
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
    with get_pool().connection() as conn:
        if version_id is None:
            version_id = _latest_version_id(doc_id, conn)
        cur = conn.cursor()
        ids = [
            cur.execute(
                "INSERT INTO chunks (doc_id, version_id, seq, text, meta_jsonb,"
                " acl_labels, acl_domain, effective_at, expired_at, status)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (doc_id, version_id, *p),
            ).fetchone()[0]
            for p in params
        ]
    return ids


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
