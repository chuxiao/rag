"""Task 2: PG knowledge-layer schema + client behaviour against the live PG.

No mocks: every test writes and reads the real `rag` database (design §3.8 —
PG is the single source of truth; Milvus is rebuilt from these tables later).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from services.common import pg


@pytest.fixture(autouse=True)
def clean_knowledge_tables(pg_ready, pg_pool):
    """Start each test from an empty knowledge layer for deterministic ids.
    Depends on pg_ready so an unreachable PG fails/skips before any SQL runs."""
    with pg_pool.connection() as conn:
        conn.execute(
            "TRUNCATE chunks, document_versions, documents, audit_log "
            "RESTART IDENTITY CASCADE"
        )
    yield


def test_insert_document_and_chunks_are_active(pg_pool):
    now = int(time.time())
    doc_id = pg.insert_document(
        source_uri="s3://rag-evidence/raw/hr-policy.pdf",
        content_hash="sha256:abc123",
    )
    chunk_ids = pg.insert_chunks(
        doc_id,
        [
            {
                "seq": 0,
                "text": "报销上限为每月 3000 元",
                "meta": {"page": 1},
                "acl_labels": ["g-hr"],
                "acl_domain": "hr",
            },
            {"seq": 1, "text": "报销需提供发票原件"},
        ],
    )

    assert len(chunk_ids) == 2 and len(set(chunk_ids)) == 2

    active = pg.active_chunks_by_doc(doc_id, now)
    assert [c["id"] for c in active] == chunk_ids  # ordered by seq
    assert active[0]["text"] == "报销上限为每月 3000 元"
    assert active[0]["acl_labels"] == ["g-hr"]
    assert active[0]["acl_domain"] == "hr"
    assert active[0]["meta_jsonb"] == {"page": 1}
    # defaults: no ACL snapshot / open-ended time window / active
    assert active[1]["acl_labels"] == []
    assert active[1]["acl_domain"] == ""
    assert active[1]["expired_at"] is None
    assert all(c["status"] == 1 for c in active)

    # document row + its initial knowledge version were created in one tx
    with pg_pool.connection() as conn:
        doc = conn.execute(
            "SELECT status, content_hash FROM documents WHERE id = %s", (doc_id,)
        ).fetchone()
        version = conn.execute(
            "SELECT version, effective_at FROM document_versions WHERE doc_id = %s",
            (doc_id,),
        ).fetchone()
    assert doc == (1, "sha256:abc123")
    assert version[0] == 1
    assert abs(version[1] - now) <= 2  # effective_at defaults to now (unix s)


def test_mark_deleted_flips_status_and_returns_chunk_ids(pg_pool):
    doc_id = pg.insert_document(
        source_uri="s3://rag-evidence/raw/secret.pdf",
        content_hash="sha256:def456",
    )
    secret_text = "绝密：并购计划详情"
    chunk_ids = pg.insert_chunks(
        doc_id,
        [{"seq": i, "text": f"{secret_text} #{i}"} for i in range(3)],
    )

    deleted = pg.mark_deleted(doc_id)

    assert sorted(deleted) == sorted(chunk_ids)
    assert pg.active_chunks_by_doc(doc_id, int(time.time())) == []

    with pg_pool.connection() as conn:
        chunk_rows = conn.execute(
            "SELECT id, status FROM chunks WHERE doc_id = %s", (doc_id,)
        ).fetchall()
        doc_status = conn.execute(
            "SELECT status FROM documents WHERE id = %s", (doc_id,)
        ).fetchone()[0]
        audits = conn.execute(
            "SELECT actor, action, target, evidence FROM audit_log WHERE target = %s",
            (str(doc_id),),
        ).fetchall()

    # soft delete = status change only, applied to every chunk of the doc
    assert all(status == 0 for _, status in chunk_rows)
    assert doc_status == 0

    # audit records operation metadata only — never content fragments (R4)
    assert len(audits) == 1
    actor, action, target, evidence = audits[0]
    assert actor == "system"
    assert action == "document.delete"
    assert target == str(doc_id)
    assert evidence["chunk_ids"] == deleted
    assert secret_text not in json.dumps(evidence, ensure_ascii=False)

    # idempotent: a second delete flips nothing; unknown doc is a no-op
    assert pg.mark_deleted(doc_id) == []
    assert pg.mark_deleted(999999) == []


def test_future_effective_version_excluded_until_effective(pg_pool):
    now = int(time.time())
    future = now + 3600
    doc_id = pg.insert_document(
        source_uri="s3://rag-evidence/raw/expense-v2.pdf",
        content_hash="sha256:789abc",
        effective_at=now,
    )
    v1_ids = pg.insert_chunks(
        doc_id, [{"seq": 0, "text": "报销上限 v1", "effective_at": now}]
    )
    v2_version_id = pg.insert_document_version(doc_id, effective_at=future)
    v2_ids = pg.insert_chunks(
        doc_id,
        [{"seq": 0, "text": "报销上限 v2", "effective_at": future}],
        version_id=v2_version_id,
    )
    # a row whose time window has already closed never comes back
    expired_id = pg.insert_chunks(
        doc_id,
        [{
            "seq": 9,
            "text": "已失效条款",
            "effective_at": now - 7200,
            "expired_at": now - 3600,
        }],
    )[0]

    active_now = pg.active_chunks_by_doc(doc_id, now)
    assert [c["id"] for c in active_now] == v1_ids  # v1 is current until v2 lands
    active_now_ids = {c["id"] for c in active_now}
    assert v2_ids[0] not in active_now_ids  # scheduled, not yet effective
    assert expired_id not in active_now_ids  # window closed

    # state at a future date T: exactly the scheduled version is readable —
    # the switch closed v1, so v1 must NOT stack on top of v2
    active_at_future = pg.active_chunks_by_doc(doc_id, future + 1)
    assert [c["id"] for c in active_at_future] == v2_ids
    assert expired_id not in {c["id"] for c in active_at_future}

    # the switch closed the superseded version row in the same transaction
    with pg_pool.connection() as conn:
        windows = conn.execute(
            "SELECT version, effective_at, expired_at FROM document_versions "
            "WHERE doc_id = %s ORDER BY version",
            (doc_id,),
        ).fetchall()
    assert windows == [(1, now, future), (2, future, None)]


def test_pool_exits_clean_without_explicit_close(pg_ready):
    """A process that uses the pool and exits WITHOUT closing it must not
    spew psycopg_pool shutdown noise (Exception ignored / ConnectionPool.__del__
    / PythonFinalizationError: cannot join thread at interpreter shutdown).

    The noise makes every CLI exit look like a double failure (the honest
    exit-1 of `make ingest` plus a scary traceback). The pool must register
    its own atexit close so worker threads join BEFORE interpreter
    finalization blocks thread joins.
    """
    script = "from services.common import pg; pg.ensure_schema()"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"subprocess failed:\n{proc.stderr}"
    assert "Exception ignored" not in proc.stderr, proc.stderr
    assert "PythonFinalizationError" not in proc.stderr, proc.stderr
