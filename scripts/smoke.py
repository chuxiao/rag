#!/usr/bin/env python3
"""make smoke (plan acceptance #2): 中文问题 → 带引用的回答 → 删除该文档 → 再查不可达.

Runs against the live `make up` stack (PG / Milvus / MinIO / embed-svc /
rerank-svc / Ollama; host-published endpoints, same overrides as `make ingest`).
Flow:

  1. write a unique-content doc to a temp dir and ingest it through the Task 6
     writer (PG truth + Milvus rows + MinIO evidence) — the uuid4 content
     keeps the sha256 idempotency gate from skipping;
  2. ask POST /query (in-process ASGI — no second terminal needed) and expect
     a non-empty cited answer that references the ingested doc;
  3. delete the document through the Task 9 admin chain (PG flip + Milvus
     delete; MinIO evidence retained, 查询不可达口径);
  4. ask again — nothing referencing the deleted doc may come back (R4).

Exit codes: 0 = smoke passed, 1 = any step failed (reason printed).
"""

from __future__ import annotations

import sys
import tempfile
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # direct invocation: `python scripts/smoke.py`
    sys.path.insert(0, str(REPO))

from services.common.milvus import COLLECTION, ensure_collection, get_client  # noqa: E402
from services.ingest.writer import EVIDENCE_BUCKET, ingest_file  # noqa: E402


def _fail(message: str) -> None:
    print(f"smoke FAILED: {message}", file=sys.stderr)
    raise SystemExit(1)


def _poll(check, *, seconds: float, message: str) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if check():
                return
        except Exception:
            pass
        time.sleep(1.0)
    _fail(f"{message} (waited {seconds:.0f}s)")


def _count(client, expr: str) -> int:
    rows = client.query(COLLECTION, filter=expr, output_fields=["count(*)"])
    return int(rows[0]["count(*)"])


def main() -> int:
    run = uuid.uuid4().hex[:12]
    marker = f"DOC-{run}-SMOKE"
    question = "星尘-10 深空中继站的燃料加注周期是多久？"

    # ---- 1. ingest a unique-content doc through the real writer ----
    tmp = Path(tempfile.mkdtemp(prefix="rag-smoke-"))
    doc = tmp / "stardust10-relay.md"
    doc.write_text(
        f"# 星尘-10 深空中继站运维手册\n\n"
        f"文档编号 {marker}。\n\n"
        f"## 燃料加注\n\n"
        f"星尘-10 深空中继站的燃料加注周期为 180 天一次；加注作业由地面站远程"
        f"执行，加注完成后 24 小时内上传存量校验报告。\n",
        encoding="utf-8",
    )
    ensure_collection()
    result = ingest_file(doc)
    if result.doc_id <= 0:
        _fail(f"ingest produced no doc for {doc}")
    if result.targets_failed:
        _fail(f"milvus write failed on {result.targets_failed}")
    doc_id = result.doc_id
    print(f"[1/4] ingested {doc.name} -> doc {doc_id} ({result.n_chunks} chunks)")

    client = get_client()
    _poll(
        lambda: _count(client, f"doc_id == {doc_id}") > 0,
        seconds=30,
        message=f"doc {doc_id} never visible in milvus",
    )

    # ---- 2. cited answer from /query ----
    from fastapi.testclient import TestClient

    from services.admin.delete import delete_document
    from services.rag_api.app import app
    from services.rag_api.retrieval import retrieve

    http = TestClient(app)
    response = http.post("/query", json={"question": question, "user_groups": ["public"]})
    if response.status_code != 200:
        _fail(f"/query returned {response.status_code}: {response.text[:400]}")
    body = response.json()
    answer, citations = body.get("answer", ""), body.get("citations", [])
    if not (answer or "").strip():
        _fail(f"/query returned an empty answer: {body}")
    if not citations:
        _fail(f"/query returned no citations: {body}")
    if not any(c.get("doc_id") == doc_id for c in citations):
        _fail(f"citations never reference the ingested doc {doc_id}: {citations}")
    if body.get("degraded"):
        print(f"      (degraded tolerated: {body.get('warning')})")
    print(f"[2/4] cited answer ({len(citations)} citation(s)): {answer.strip()[:80]}...")

    # ---- 3. delete through the Task 9 admin chain ----
    deleted = delete_document(doc_id)
    if not deleted.chunk_ids:
        _fail(f"delete_document({doc_id}) flipped no chunks")
    if deleted.targets_failed:
        _fail(f"milvus delete failed on {deleted.targets_failed}")
    _poll(
        lambda: _count(client, f"doc_id == {doc_id}") == 0,
        seconds=30,
        message=f"doc {doc_id} still present in milvus after delete",
    )
    # 查询不可达口径: evidence objects stay in MinIO
    evidence_refs = body_evidence_refs(doc_id)
    from services.ingest.writer import _minio_client

    minio = _minio_client()
    for key in evidence_refs:
        minio.stat_object(EVIDENCE_BUCKET, key)  # raises when absent
    print(
        f"[3/4] deleted doc {doc_id} ({len(deleted.chunk_ids)} chunks); "
        f"evidence retained: {', '.join(evidence_refs)}"
    )

    # ---- 4. R4: unreachable again ----
    post = retrieve(question, ["public"], top_k=10)
    if doc_id in {c.doc_id for c in post.chunks}:
        _fail(f"deleted doc {doc_id} still retrievable: {[c.id for c in post.chunks]}")
    response = http.post("/query", json={"question": question, "user_groups": ["public"]})
    if response.status_code not in (200, 503):
        _fail(f"post-delete /query returned {response.status_code}: {response.text[:400]}")
    body = response.json()
    citations = (
        body.get("citations", [])
        if response.status_code == 200
        else body["retrieval"]["citations"]
    )
    if any(c.get("doc_id") == doc_id for c in citations):
        _fail(f"post-delete /query still cites the deleted doc: {citations}")
    if response.status_code == 200 and marker in (body.get("answer") or ""):
        _fail("post-delete answer contains the deleted doc's unique marker")
    print("[4/4] post-delete: retrieve() and /query are both blind to the doc (R4)")

    print("smoke PASSED")
    return 0


def body_evidence_refs(doc_id: int) -> list[str]:
    """Evidence keys recorded on the doc's open version row by the writer."""
    from services.common import pg

    with pg.get_pool().connection() as conn:
        rows = conn.execute(
            "SELECT evidence_refs FROM document_versions "
            "WHERE doc_id = %s AND expired_at IS NULL",
            (doc_id,),
        ).fetchall()
    if not rows or not rows[0][0]:
        _fail(f"doc {doc_id} has no recorded evidence_refs")
    return list(rows[0][0])


if __name__ == "__main__":
    raise SystemExit(main())
