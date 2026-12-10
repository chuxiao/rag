"""Soft-delete chain + two-class reconciliation tests (Task 9, R4 red line).

Everything runs against the LIVE stack, self-contained per the Task 9 ruling:
the known fixture pollution (test_pg_schema TRUNCATE, test_milvus_schema
drop_collection) means no test may assume prior state — every test creates
exactly what it needs and scopes all existence/absence assertions to ids it
made itself. Class counts are re-derived from the same PG/Milvus truth the
implementation must diff, so a polluted stack cannot vacuate or flake them.

Test map (plan Step 1 + controller rulings):
  (a) delete_document -> retrieve() AND POST /query both blind to the deleted
      doc (R4 red line, ruling 5); MinIO evidence objects RETAINED (查询不可达
      口径, design 3.9 — soft delete never touches the evidence bucket).
  (b) class-1 orphan: hand-crafted Milvus row whose id has no PG chunk ->
      reconcile deletes it + audit row (actor=reconcile, action=purge_orphan,
      target=chunk id, evidence={target: uri, reason: not_active_in_pg}).
  (c) class-2 desync: PG chunk window already closed (expired_at <= now,
      status still 1) but the Milvus row still has expired_at NULL ->
      reconcile UPDATES the row's expired_at to the PG value (not delete —
      history queryability by date survives; the retrieval filter excludes
      it) + audit row (action=sync_expired). Direct-insert construction
      (sanctioned by the ruling: simplest path with no fixture-order
      dependency).
  (d) double delete idempotent: no error, no state flip on the second call —
      pg.py's existing mark_deleted semantics are honored (it writes a
      document.delete audit row on EVERY call for an existing doc, even when
      nothing flips; audit consistency across repeated calls was a deferred
      minor and is pinned here as recorded behavior).
  (b2) race guard (fix round 1): a PG chunk committed AFTER reconcile's
      snapshot but BEFORE the purge must NOT be deleted as an orphan —
      over-deletion is not self-healing, so reconcile re-reads PG truth
      immediately before the delete call (simulated honestly at the
      sanctioned pg.active_chunk_ids seam: first read stale, later reads
      fresh), while a genuine orphan in the same run is still purged.

Both reconcile classes must use Milvus query iteration for id extraction,
NOT get_collection_stats (row_count lags on growing segments — Task 6 fact).

Discipline: unreachable infra FAILs by default, SKIPs under --skip-infra.
"""

import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from services.common.settings import milvus_targets

COLLECTION = "chunks_v1"
EMBED_SVC_HOST = os.environ.get("EMBED_SVC_TEST_BASE", "http://127.0.0.1:8001")
RERANK_SVC_HOST = os.environ.get("RERANK_SVC_TEST_BASE", "http://127.0.0.1:8003")
OLLAMA_HOST = "http://127.0.0.1:11434"


# --------------------------------------------------------------------------- #
# Module gates (same discipline as tests/test_ingest.py / test_e2e_api.py)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module", autouse=True)
def host_endpoints():
    """Point settings at the host-published endpoints for the whole module."""
    from services.common.settings import settings

    saved = (settings.EMBED_SVC_BASE, settings.RERANK_SVC_BASE, settings.OLLAMA_BASE)
    settings.EMBED_SVC_BASE = EMBED_SVC_HOST
    settings.RERANK_SVC_BASE = RERANK_SVC_HOST
    settings.OLLAMA_BASE = OLLAMA_HOST
    yield
    settings.EMBED_SVC_BASE, settings.RERANK_SVC_BASE, settings.OLLAMA_BASE = saved


@pytest.fixture(scope="module", autouse=True)
def stack_ready(request):
    """Dial PG (apply the knowledge-layer schema) and Milvus (ensure
    chunks_v1 on every target) once per module, before any test writes."""
    from services.common import pg
    from services.common.milvus import ensure_collection
    from services.common.settings import settings

    messages = []
    try:
        with pg.get_pool().connection() as conn:
            conn.execute("SELECT 1")
        pg.ensure_schema()
        for uri in milvus_targets():
            ensure_collection(uri)
        return
    except Exception as exc:
        messages.append(f"{type(exc).__name__}: {exc}")

    message = "stack unreachable (pg/milvus): " + "; ".join(messages) + f" (pg dsn {settings.PG_DSN})"
    if request.config.getoption("--skip-infra"):
        pytest.skip(message)
    pytest.fail(message, pytrace=False)


@pytest.fixture(scope="module", autouse=True)
def model_services_ready(request, host_endpoints):
    """(a) ingests and retrieves for real; (b)-(d) share the module survivor
    doc, which is writer-ingested too."""
    import httpx

    from services.common.settings import settings

    for name, base in (
        ("embed-svc", settings.EMBED_SVC_BASE),
        ("rerank-svc", settings.RERANK_SVC_BASE),
    ):
        deadline = time.monotonic() + 120.0
        last = "never dialed"
        ready = False
        while time.monotonic() < deadline:
            try:
                with httpx.Client(trust_env=False, timeout=5.0) as client:
                    r = client.get(f"{base}/healthz")
                body = r.json()
                last = f"healthz {r.status_code}: {body}"
                if r.status_code == 200 and body.get("ready"):
                    ready = True
                    break
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0)
        if not ready:
            message = f"{name} not ready at {base}: {last}"
            if request.config.getoption("--skip-infra"):
                pytest.skip(message)
            pytest.fail(message)


# --------------------------------------------------------------------------- #
# Helpers (all assertions scope to ids this test created)
# --------------------------------------------------------------------------- #


def _unique_run() -> str:
    return uuid.uuid4().hex[:12]


def _dummy_dense() -> list[float]:
    """Static 512-d vector: reconcile and delete are id-set logic over
    PG/Milvus, not similarity — the vector only has to satisfy the schema."""
    return [0.1] * 512


def _pg_exec(sql: str, params: tuple = ()):
    from services.common import pg

    with pg.get_pool().connection() as conn:
        return conn.execute(sql, params).fetchall()


def _audits(action: str, target: str | None = None):
    sql = "SELECT actor, action, target, evidence FROM audit_log WHERE action = %s"
    params: list = [action]
    if target is not None:
        sql += " AND target = %s"
        params.append(target)
    return _pg_exec(sql, tuple(params))


def _count(client, expr: str) -> int:
    rows = client.query(COLLECTION, filter=expr, output_fields=["count(*)"])
    return int(rows[0]["count(*)"])


def _poll(assertion, *, seconds: float = 30.0, message: str = "condition never held"):
    """Growing-segment visibility lag after insert/delete: poll until the
    assertion holds instead of flaking on a one-shot query."""
    deadline = time.monotonic() + seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if assertion():
                return
            last_error = None
        except Exception as exc:  # transient server busy / visibility window
            last_error = exc
        time.sleep(1.0)
    raise AssertionError(
        f"{message} within {seconds}s"
        + (f" (last error: {type(last_error).__name__}: {last_error})" if last_error else "")
    )


def _milvus_client():
    from pymilvus import MilvusClient

    from services.common.settings import settings

    return MilvusClient(uri=settings.MILVUS_URI, timeout=30.0)


def _ingest_and_wait(client, path: Path):
    """Live writer ingest + visibility wait (self-contained fixture ruling)."""
    from services.ingest.writer import ingest_file

    result = ingest_file(path)
    assert result.doc_id > 0, f"ingest produced no doc for {result.source_uri}"
    assert result.targets_failed == [], f"milvus write failed for {result.source_uri}"
    _poll(
        lambda: _count(client, f"doc_id == {result.doc_id}") > 0,
        message=f"doc {result.doc_id} never visible in milvus",
    )
    return result


def _evidence_refs(doc_id: int) -> list[str]:
    rows = _pg_exec(
        "SELECT evidence_refs FROM document_versions "
        "WHERE doc_id = %s AND expired_at IS NULL",
        (doc_id,),
    )
    assert rows, f"doc {doc_id} has no open version row"
    return list(rows[0][0])


def _insert_raw_chunk_rows(client, rows: list[dict]) -> None:
    """Hand-crafted Milvus rows (orphan / desync construction — sanctioned by
    the Task 9 ruling). Schema-shaped, dummy dense, no sparse (BM25 function
    output is produced server-side)."""
    client.insert(COLLECTION, rows)
    client.flush(COLLECTION)


def _pg_chunk_ids(doc_id: int) -> list[int]:
    return [
        row[0]
        for row in _pg_exec(
            "SELECT id FROM chunks WHERE doc_id = %s ORDER BY id", (doc_id,)
        )
    ]


def _milvus_ids(client) -> set[int]:
    """Same id-extraction the implementation must use: query iteration, not
    get_collection_stats (row_count lags on growing segments — Task 6 fact)."""
    ids: set[int] = set()
    it = client.query_iterator(
        COLLECTION, batch_size=1000, filter="id >= 0", output_fields=["id"]
    )
    try:
        while True:
            batch = it.next()
            if not batch:
                break
            ids.update(int(row["id"]) for row in batch)
    finally:
        it.close()
    return ids


def _pg_active_ids() -> set[int]:
    from services.common.pg import active_chunk_ids

    return active_chunk_ids()


# --------------------------------------------------------------------------- #
# Shared module survivor: one live-ingested doc that NO test deletes — the
# "survivor" every reconcile test uses to prove the purge never over-reaches.
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def survivor(tmp_path_factory):
    """One writer-ingested doc (PG truth + Milvus rows), ingested once per
    module into a pytest-managed temp dir, never deleted by any test here."""
    from services.ingest.writer import ingest_file

    client = _milvus_client()
    run = _unique_run()
    path = tmp_path_factory.mktemp("rag-task9-survivor") / "reconcile-survivor.md"
    path.write_text(
        f"# 磐石存储集群巡检手册\n\n"
        f"文档编号 DOC-{run}-S。\n\n"
        f"## 巡检要求\n\n"
        f"磐石存储集群的巡检周期为每 7 天一次；巡检报告需在 3 个工作日内归档，"
        f"发现坏道超过 5 块时升级为 P1 事件。\n",
        encoding="utf-8",
    )
    result = ingest_file(path)
    assert result.doc_id > 0, f"survivor ingest produced no doc ({result.source_uri})"
    assert result.targets_failed == [], "survivor milvus write failed"
    _poll(
        lambda: _count(client, f"doc_id == {result.doc_id}") > 0,
        message="survivor doc never visible in milvus",
    )
    chunk_ids = _pg_chunk_ids(result.doc_id)
    assert chunk_ids, "survivor doc produced no PG chunks"
    return SimpleNamespace(
        client=client, doc_id=result.doc_id, chunk_ids=chunk_ids, run=run
    )


# --------------------------------------------------------------------------- #
# (a) R4 red line: delete -> retrieve() and /query both blind to the doc
# --------------------------------------------------------------------------- #


def test_a_deleted_document_unreachable_in_retrieve_and_query(tmp_path, milvus_ready):
    from fastapi.testclient import TestClient

    from services.admin.delete import delete_document
    from services.rag_api.app import app
    from services.rag_api.retrieval import retrieve

    run = _unique_run()
    marker = f"DOC-{run}-X"
    path = tmp_path / "stardust9-decommission.md"
    path.write_text(
        f"# 星尘-9 型观测卫星退役手册\n\n"
        f"文档编号 {marker}。\n\n"
        f"## 退役审批\n\n"
        f"星尘-9 型观测卫星的退役流程由总师办审批：需提前 90 天提交退役申请单，"
        f"完成测控链路数据归档后由总师办签发退役批准书。\n",
        encoding="utf-8",
    )
    question = "星尘-9 型观测卫星的退役流程由谁审批？"
    result = _ingest_and_wait(milvus_ready, path)
    doc_id = result.doc_id
    deleted_chunk_ids = set(_pg_chunk_ids(doc_id))

    # pre-delete: the doc IS reachable (the red line must be non-vacuous)
    pre = retrieve(question, ["public"], top_k=10)
    assert doc_id in {c.doc_id for c in pre.chunks}, (
        f"fixture doc {doc_id} not retrievable before delete: "
        f"{sorted({c.doc_id for c in pre.chunks})}"
    )

    evidence_refs = _evidence_refs(doc_id)
    assert len(evidence_refs) >= 2, "writer must record original+parsed evidence keys"

    deleted = delete_document(doc_id)
    assert sorted(deleted.chunk_ids) == sorted(deleted_chunk_ids)

    _poll(
        lambda: _count(milvus_ready, f"doc_id == {doc_id}") == 0,
        message=f"doc {doc_id} still present in milvus after delete_document",
    )

    # retrieve() red line: neither doc_id nor any of its chunk ids resurface
    post = retrieve(question, ["public"], top_k=10)
    post_doc_ids = {c.doc_id for c in post.chunks}
    post_chunk_ids = {c.id for c in post.chunks}
    assert doc_id not in post_doc_ids, (
        f"deleted doc still retrieved: {sorted(post_doc_ids)}"
    )
    assert not (post_chunk_ids & deleted_chunk_ids), (
        f"deleted chunks still retrieved: {sorted(post_chunk_ids & deleted_chunk_ids)}"
    )

    # /query red line (200 with citations when Ollama is up, 503 检索直出 when
    # it is down — both shapes embed the retrieval references)
    client = TestClient(app)
    response = client.post(
        "/query", json={"question": question, "user_groups": ["public"]}
    )
    assert response.status_code in (200, 503), response.text
    body = response.json()
    citations = (
        body["citations"]
        if response.status_code == 200
        else body["retrieval"]["citations"]
    )
    for citation in citations:
        assert citation["doc_id"] != doc_id, (
            f"/query still cites the deleted doc: {citation}"
        )
    if response.status_code == 200:
        # the unique run marker never reached the model (doc unretrievable),
        # so a fabricated answer cannot contain it either
        assert marker not in body["answer"]

    # MinIO evidence RETAINED (查询不可达口径): objects still exist post-delete
    from services.ingest.writer import EVIDENCE_BUCKET, _minio_client

    minio = _minio_client()
    for key in evidence_refs:
        stat = minio.stat_object(EVIDENCE_BUCKET, key)
        assert stat.object_name == key

    # audit trail: PG system row (pg.mark_deleted) + admin row (delete_document)
    assert len(_audits("document.delete", str(doc_id))) >= 1
    admin_rows = _audits("delete_document", str(doc_id))
    assert len(admin_rows) == 1
    assert admin_rows[0][0] == "admin_cli"
    assert sorted(admin_rows[0][3]["chunk_ids"]) == sorted(deleted_chunk_ids)

    # PG truth: the deleted doc's chunks left the active set reconcile diffs on
    assert not (deleted_chunk_ids & _pg_active_ids())


# --------------------------------------------------------------------------- #
# (b) class-1 orphan purge
# --------------------------------------------------------------------------- #


def test_b_reconcile_purges_orphan_and_writes_audit(survivor, milvus_ready):
    from services.admin.reconcile import reconcile
    from services.common.pg import active_chunk_ids
    from services.rag_api.retrieval import build_time_filter

    orphan_id = int(time.time() * 1000)  # far above any local PG identity
    assert _count(milvus_ready, f"id == {orphan_id}") == 0, "orphan id collision"
    assert orphan_id not in active_chunk_ids(), "orphan id must have no PG chunk"

    _insert_raw_chunk_rows(
        milvus_ready,
        [
            {
                "id": orphan_id,
                "text": f"孤儿向量探针 {survivor.run}：本行没有对应的 PG chunk。",
                "dense": _dummy_dense(),
                "doc_id": orphan_id,
                "version_id": 1,
                "acl_labels": ["public"],
                "acl_domain": "public",
                "effective_at": int(time.time()),
                "expired_at": None,
                "status": 1,
            }
        ],
    )
    _poll(
        lambda: _count(milvus_ready, f"id == {orphan_id}") == 1,
        message="orphan row never became visible",
    )

    # the expected class-1 diff, derived independently from PG/Milvus truth
    expected_orphans = _milvus_ids(milvus_ready) - active_chunk_ids()
    assert orphan_id in expected_orphans, "fixture orphan missing from the expected diff"

    report = reconcile()

    uri = milvus_targets()[0]
    assert report.targets[uri]["purged_orphans"] == len(expected_orphans)
    _poll(
        lambda: _count(milvus_ready, f"id == {orphan_id}") == 0,
        message="orphan row survived reconcile",
    )

    # the purge never over-reaches: the survivor's PG-active rows stay put
    assert (
        _count(milvus_ready, f"doc_id == {survivor.doc_id}") == len(survivor.chunk_ids)
    )

    rows = _audits("purge_orphan", str(orphan_id))
    assert len(rows) == 1, f"expected exactly one purge_orphan audit row, got {len(rows)}"
    actor, _action, _target, evidence = rows[0]
    assert actor == "reconcile"
    assert evidence["target"] == uri
    assert evidence["reason"] == "not_active_in_pg"

    # the survivor's rows still match the one true visibility filter (sanity
    # that reconcile touched nothing but the orphan)
    assert (
        _count(milvus_ready, f"doc_id == {survivor.doc_id} && {build_time_filter()}")
        == len(survivor.chunk_ids)
    )


# --------------------------------------------------------------------------- #
# (b2) race guard: fresh PG re-read before the purge (fix round 1)
# --------------------------------------------------------------------------- #


def test_b2_fresh_pg_doublecheck_rescues_racing_ingest_row(
    survivor, milvus_ready, monkeypatch
):
    """A PG chunk committed AFTER reconcile's snapshot but BEFORE the purge
    must not be purged as an orphan: the next run's diff cannot see rows
    already deleted, the writer's sha256 gate makes re-ingest skip, and
    pending_reindex re-sync is Plan B — over-deletion is permanent.

    Simulated at the sanctioned seam (pg.active_chunk_ids): the FIRST read
    (the snapshot) returns the real active set minus this chunk — the state
    an in-flight ingest produces — and every later read (the pre-delete
    double-check) returns the true set. A genuine orphan in the SAME run
    must still be purged: the guard rescues, it does not over-guard."""
    from services.admin.reconcile import reconcile
    from services.common import pg
    from services.common.pg import insert_document_with_chunks

    # the "racing ingest" row: real PG chunk + its Milvus row, committed
    # just before reconcile starts but invisible to the stale snapshot
    run = _unique_run()
    now = int(time.time())
    text = f"竞态守卫探针 {run}：本 chunk 在快照之后提交。"
    doc_id, version_id, chunk_ids = insert_document_with_chunks(
        source_uri=f"probe://reconcile/racing-{run}",
        content_hash=f"probe-sha256-{run}",
        rows=[
            {
                "seq": 0,
                "text": text,
                "acl_labels": ["public"],
                "acl_domain": "public",
                "effective_at": now,
                "expired_at": None,
                "status": 1,
            }
        ],
    )
    chunk_id = chunk_ids[0]
    _insert_raw_chunk_rows(
        milvus_ready,
        [
            {
                "id": chunk_id,
                "text": text,
                "dense": _dummy_dense(),
                "doc_id": doc_id,
                "version_id": version_id,
                "acl_labels": ["public"],
                "acl_domain": "public",
                "effective_at": now,
                "expired_at": None,
                "status": 1,
            }
        ],
    )
    _poll(
        lambda: _count(milvus_ready, f"id == {chunk_id}") == 1,
        message="racing row never became visible",
    )

    # a genuine orphan in the same run: no PG row behind it, must be purged
    orphan_id = int(time.time() * 1000) + 1
    assert _count(milvus_ready, f"id == {orphan_id}") == 0, "orphan id collision"
    _insert_raw_chunk_rows(
        milvus_ready,
        [
            {
                "id": orphan_id,
                "text": f"真孤儿对照探针 {run}：本行没有对应的 PG chunk。",
                "dense": _dummy_dense(),
                "doc_id": orphan_id,
                "version_id": 1,
                "acl_labels": ["public"],
                "acl_domain": "public",
                "effective_at": now,
                "expired_at": None,
                "status": 1,
            }
        ],
    )
    _poll(
        lambda: _count(milvus_ready, f"id == {orphan_id}") == 1,
        message="control orphan never became visible",
    )

    real_active = pg.active_chunk_ids
    reads = {"n": 0}

    def stale_then_fresh():
        reads["n"] += 1
        base = real_active()
        if reads["n"] == 1:  # the snapshot: predates the racing commit
            return base - {chunk_id}
        return base  # the pre-delete double-check: sees the commit

    monkeypatch.setattr(pg, "active_chunk_ids", stale_then_fresh)

    report = reconcile()

    # rescued: the racing row survives and leaves no purge audit
    assert _count(milvus_ready, f"id == {chunk_id}") == 1, (
        "racing-ingest row was purged — the fresh PG double-check did not run"
    )
    assert _audits("purge_orphan", str(chunk_id)) == []

    # over-guard check: the genuine orphan in the same run IS purged
    _poll(
        lambda: _count(milvus_ready, f"id == {orphan_id}") == 0,
        message="genuine control orphan survived reconcile",
    )
    assert len(_audits("purge_orphan", str(orphan_id))) == 1
    assert report.targets[milvus_targets()[0]]["purged_orphans"] == 1

    # the guard actually re-read: exactly the stale-then-fresh sequence ran
    assert reads["n"] >= 2, "reconcile must read PG truth more than once"


# --------------------------------------------------------------------------- #
# (c) class-2 expired-window sync
# --------------------------------------------------------------------------- #


def test_c_reconcile_syncs_expired_window_and_writes_audit(survivor, milvus_ready):
    from services.admin.reconcile import reconcile
    from services.common.pg import insert_document_with_chunks
    from services.rag_api.retrieval import build_time_filter

    run = _unique_run()
    now = int(time.time())
    effective = now - 7200
    expired = now - 3600
    text = f"过期窗口探针 {run}：本条款已于昨日废止，仅保留历史可查。"
    doc_id, version_id, chunk_ids = insert_document_with_chunks(
        source_uri=f"probe://reconcile/expired-{run}",
        content_hash=f"probe-sha256-{run}",
        rows=[
            {
                "seq": 0,
                "text": text,
                "acl_labels": ["public"],
                "acl_domain": "public",
                "effective_at": effective,
                "expired_at": expired,
                "status": 1,
            }
        ],
        effective_at=effective,
    )
    chunk_id = chunk_ids[0]

    # the desync: PG window closed, Milvus row still expired_at NULL
    _insert_raw_chunk_rows(
        milvus_ready,
        [
            {
                "id": chunk_id,
                "text": text,
                "dense": _dummy_dense(),
                "doc_id": doc_id,
                "version_id": version_id,
                "acl_labels": ["public"],
                "acl_domain": "public",
                "effective_at": effective,
                "expired_at": None,
                "status": 1,
            }
        ],
    )
    _poll(
        lambda: _count(milvus_ready, f"id == {chunk_id}") == 1,
        message="desync row never became visible",
    )

    report = reconcile()

    uri = milvus_targets()[0]
    assert report.targets[uri]["synced_expired"] >= 1

    # the row was UPDATED, not deleted: still queryable, expired_at = PG value
    row = milvus_ready.query(
        COLLECTION, filter=f"id == {chunk_id}", output_fields=["expired_at", "status"]
    )
    assert row, "synced row must survive reconcile (history queryability)"
    assert int(row[0]["expired_at"]) == expired
    assert int(row[0]["status"]) == 1

    # ...and the retrieval filter excludes it (sync must not resurrect content)
    assert (
        _count(milvus_ready, f"id == {chunk_id} && {build_time_filter(now)}") == 0
    ), "expired row matches the visibility filter after sync"

    audit_rows = _audits("sync_expired", str(chunk_id))
    assert len(audit_rows) == 1, (
        f"expected exactly one sync_expired row, got {len(audit_rows)}"
    )
    actor, _action, _target, evidence = audit_rows[0]
    assert actor == "reconcile"
    assert evidence["target"] == uri
    assert int(evidence["expired_at"]) == expired

    # survivor untouched
    assert (
        _count(milvus_ready, f"doc_id == {survivor.doc_id}") == len(survivor.chunk_ids)
    )


# --------------------------------------------------------------------------- #
# (d) double delete is idempotent
# --------------------------------------------------------------------------- #


def test_d_double_delete_is_idempotent(milvus_ready):
    from services.admin.delete import delete_document
    from services.common.pg import STATUS_DELETED, insert_document_with_chunks

    run = _unique_run()
    now = int(time.time())
    doc_id, version_id, chunk_ids = insert_document_with_chunks(
        source_uri=f"probe://delete/idem-{run}",
        content_hash=f"probe-sha256-{run}",
        rows=[
            {
                "seq": i,
                "text": f"重复删除探针 {run} 第 {i} 条。",
                "acl_labels": ["public"],
                "acl_domain": "public",
                "effective_at": now,
                "expired_at": None,
                "status": 1,
            }
            for i in range(2)
        ],
    )
    _insert_raw_chunk_rows(
        milvus_ready,
        [
            {
                "id": chunk_ids[i],
                "text": f"重复删除探针 {run} 第 {i} 条。",
                "dense": _dummy_dense(),
                "doc_id": doc_id,
                "version_id": version_id,
                "acl_labels": ["public"],
                "acl_domain": "public",
                "effective_at": now,
                "expired_at": None,
                "status": 1,
            }
            for i in range(2)
        ],
    )
    _poll(
        lambda: _count(milvus_ready, f"doc_id == {doc_id}") == 2,
        message="idempotency fixture rows never became visible",
    )

    first = delete_document(doc_id)
    assert sorted(first.chunk_ids) == sorted(chunk_ids)
    assert first.targets_failed == [], "milvus delete failed on the live stack"
    _poll(
        lambda: _count(milvus_ready, f"doc_id == {doc_id}") == 0,
        message="milvus rows survived the first delete",
    )

    second = delete_document(doc_id)  # must not raise
    assert second.chunk_ids == [], "second delete must flip nothing"
    assert second.targets_ok == [] and second.targets_failed == []

    # PG state unchanged by the second call (no state flip)
    doc_status = _pg_exec("SELECT status FROM documents WHERE id = %s", (doc_id,))[0][0]
    chunk_statuses = [
        row[0]
        for row in _pg_exec("SELECT status FROM chunks WHERE doc_id = %s", (doc_id,))
    ]
    assert doc_status == STATUS_DELETED
    assert all(status == STATUS_DELETED for status in chunk_statuses)

    # audit behavior follows pg.py's existing semantics (recorded deferred
    # minor): mark_deleted writes a document.delete row on EVERY call of an
    # existing doc — even the no-flip second call — while the admin layer
    # records only the call that actually did the Milvus work.
    assert len(_audits("document.delete", str(doc_id))) == 2
    assert len(_audits("delete_document", str(doc_id))) == 1

    # unknown doc: a no-op, never an error
    ghost = delete_document(999_999_999)
    assert ghost.chunk_ids == [] and ghost.targets_ok == [] and ghost.targets_failed == []
