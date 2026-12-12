"""Ingest pipeline tests (Task 6): parse -> chunk -> prefix -> embed -> dual write.

These tests dial the REAL stack (postgres / milvus / minio / embed-svc / ollama
on the host) — no mocks. The single sanctioned "mock" is test (d): OLLAMA_BASE
is pointed at a dead port, which is a REAL degradation exercise (R2: the
prefix call fails, ingest continues), not a stubbed pipeline.

Discipline (tests/conftest.py): unreachable infra FAILs by default, SKIPs
under --skip-infra.

Host dial note: services.common.settings defaults target the compose network
(EMBED_SVC_BASE=http://embed-svc:8001, OLLAMA_BASE=http://host.docker.internal:11434).
Tests run on the HOST, where neither name resolves, so the autouse module
fixture overrides both with the published host ports (overridable via env).

Idempotency note: the stack is persistent, so tests that must exercise a FRESH
pipeline run (fresh dedupe path) generate unique content in tmp_path instead
of re-ingesting data/samples files that earlier runs (or `make ingest`) may
have already ingested — re-ingesting those would skip and make assertions
vacuous. Sample-based tests (a)/(b) verify real end-state either way.
"""

import hashlib
import os
import time
import uuid
from pathlib import Path

import pytest

from services.common.settings import settings

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "data" / "samples"
EMBED_SVC_HOST = os.environ.get("EMBED_SVC_TEST_BASE", "http://127.0.0.1:8001")
OLLAMA_HOST = os.environ.get("OLLAMA_TEST_BASE", "http://127.0.0.1:11434")
COLLECTION = "chunks_v1"


@pytest.fixture(scope="module", autouse=True)
def host_endpoints():
    """Point settings at the host-published endpoints for the whole module."""
    saved = (settings.EMBED_SVC_BASE, settings.OLLAMA_BASE)
    settings.EMBED_SVC_BASE = EMBED_SVC_HOST
    settings.OLLAMA_BASE = OLLAMA_HOST
    yield
    settings.EMBED_SVC_BASE, settings.OLLAMA_BASE = saved


@pytest.fixture(scope="module", autouse=True)
def hf_mirror_env():
    """Docling downloads layout/tableformer weights from HF on first convert;
    huggingface.co is unreachable from this network, so default to the mirror
    (same policy as docker-compose). Must be set before docling's first import."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    yield


@pytest.fixture(scope="module", autouse=True)
def milvus_collection_ready(request):
    """Writer startup discipline (ruling 5): chunks_v1 exists on every target
    before any test writes. Fresh stacks self-heal here; unreachable Milvus
    FAILs by default (SKIP under --skip-infra), same as conftest fixtures."""
    from services.common.milvus import ensure_collection
    from services.common.settings import milvus_targets

    try:
        for uri in milvus_targets():
            ensure_collection(uri)
    except Exception as exc:
        message = f"milvus unreachable (ensure_collection): {type(exc).__name__}: {exc}"
        if request.config.getoption("--skip-infra"):
            pytest.skip(message)
        pytest.fail(message, pytrace=False)


def _wait_embed_svc(seconds: float = 120.0) -> None:
    import httpx

    deadline = time.monotonic() + seconds
    last = "never dialed"
    while time.monotonic() < deadline:
        try:
            with httpx.Client(trust_env=False, timeout=5.0) as client:
                r = client.get(f"{settings.EMBED_SVC_BASE}/healthz")
            body = r.json()
            last = f"healthz {r.status_code}: {body}"
            if r.status_code == 200 and body.get("ready"):
                return
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    pytest.fail(f"embed-svc not ready at {settings.EMBED_SVC_BASE}: {last}")


@pytest.fixture(scope="module", autouse=True)
def embed_svc_ready(request, host_endpoints):
    # Explicit dependency: pytest orders autouse fixtures by name, and
    # "embed_svc_ready" sorts before "host_endpoints" — without this the wait
    # would dial the in-compose default instead of the host-published port.
    try:
        _wait_embed_svc()
    except pytest.fail.Exception:
        if request.config.getoption("--skip-infra"):
            pytest.skip("embed-svc not ready")
        raise


def _pg_query(sql: str, params: tuple = ()):
    from services.common import pg

    with pg.get_pool().connection() as conn:
        return conn.execute(sql, params).fetchall()


def _pg_documents_count() -> int:
    return _pg_query("SELECT count(*) FROM documents")[0][0]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique_text(seed: str) -> str:
    """Marker token unique to one test run (keeps the persistent-stack runs fresh).

    uuid4, NOT uuid5: uuid5 is deterministic, so the same "unique" content
    would recur on every run and the content-hash idempotency gate would
    reduce the fresh-pipeline tests (d/e/g) to vacuous skip-path checks.
    Each run therefore ingests new docs (a few small rows of test residue)."""
    return f"MARKER{uuid.uuid4().hex[:12]}"


def _search_with_retry(
    milvus_ready,
    query_vec: list[float],
    *,
    filter_expr: str | None = None,
    limit: int = 5,
    seconds: float = 30.0,
):
    """Dense search with retry: right after a mass insert, growing-segment
    visibility and brief server busy states can make a one-shot search return
    nothing or raise — retry until the deadline instead of flaking."""
    deadline = time.monotonic() + seconds
    hits: list = []
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            hits = milvus_ready.search(
                COLLECTION,
                data=[query_vec],
                anns_field="dense",
                filter=filter_expr or "",
                limit=limit,
                output_fields=["text"],
            )
            if hits and hits[0]:
                return hits
            last_error = None
        except Exception as exc:  # transient server busy / visibility window
            last_error = exc
        time.sleep(1.0)
    if last_error is not None:
        raise last_error
    return hits


# --------------------------------------------------------------------------- #
# Pure parse-router unit tests (no infra; pin the format-router contract)
# --------------------------------------------------------------------------- #


def test_parse_markdown_router_produces_headings_table_and_code():
    from services.ingest.parse import parse_bytes

    md = (
        "# 员工手册\n\n"
        "## 第三章 休假制度\n\n"
        "年假需提前三个工作日申请。\n\n"
        "| 假期类型 | 天数 |\n"
        "|---|---|\n"
        "| 年假 | 5-15 |\n"
        "| 病假 | 按医嘱 |\n\n"
        "```python\n"
        "def days(years):\n    return 10 if years >= 10 else 5\n"
        "```\n\n"
        "以上为计算示例。\n"
    )
    blocks = parse_bytes(md.encode("utf-8"), ".md")
    kinds = [b.type for b in blocks]
    assert "heading" in kinds and "table" in kinds and "code" in kinds and "para" in kinds
    assert blocks[0].level == 1 and blocks[1].level == 2
    table = next(b for b in blocks if b.type == "table")
    assert "| 年假 | 5-15 |" in table.text
    code = next(b for b in blocks if b.type == "code")
    assert "def days" in code.text


def test_parse_txt_produces_plain_paragraphs_without_headings():
    from services.ingest.parse import parse_bytes

    txt = "第一段讲考勤。\n\n第二段讲福利。\n\n第三段讲班车。"
    blocks = parse_bytes(txt.encode("utf-8"), ".txt")
    assert [b.type for b in blocks] == ["para", "para", "para"]
    assert all(b.text.strip() for b in blocks)


def test_parse_html_walks_dom_into_blocks():
    from services.ingest.parse import parse_bytes

    html = (
        "<html><body>"
        "<h1>远程办公政策</h1>"
        "<p>每周可申请两天远程办公。</p>"
        "<table><tr><th>岗位</th><th>上限</th></tr><tr><td>研发</td><td>3 天</td></tr></table>"
        "<h2>审批流程</h2><p>需提前一天在 OA 提交申请。</p>"
        "</body></html>"
    )
    blocks = parse_bytes(html.encode("utf-8"), ".html")
    assert [b.type for b in blocks] == ["heading", "para", "table", "heading", "para"]
    assert blocks[0].level == 1 and blocks[3].level == 2
    assert "研发" in blocks[2].text and "| 岗位 | 上限 |" in blocks[2].text


def test_parse_rejects_unknown_extension_fail_closed():
    from services.ingest.parse import UnknownFormatError, parse_bytes

    with pytest.raises(UnknownFormatError):
        parse_bytes(b"\x00\x01garbage", ".bin")


def test_contextualize_dead_endpoint_returns_empty_prefix():
    """R2 unit pin: prefix degradation must return '' and never raise."""
    from services.ingest.contextualize import make_prefix

    saved = settings.OLLAMA_BASE
    settings.OLLAMA_BASE = "http://127.0.0.1:1"  # dead port, refuses instantly
    try:
        assert make_prefix("# 手册\n年假五天。", doc_title="员工手册") == ""
    finally:
        settings.OLLAMA_BASE = saved


# --------------------------------------------------------------------------- #
# Live-stack pipeline tests (a)–(f)
# --------------------------------------------------------------------------- #


def test_a_md_sample_ingested_into_pg_and_searchable_in_milvus(pg_ready, milvus_ready):
    from services.common.pg import active_chunks_by_doc
    from services.ingest.writer import embed_texts, ingest_file

    path = SAMPLES / "employee-handbook-leave.md"
    assert path.exists(), "sample md fixture missing"
    result = ingest_file(path)
    assert result.doc_id > 0

    now = int(time.time())
    rows = active_chunks_by_doc(result.doc_id, now)
    assert len(rows) > 0, "md sample produced no PG chunks"

    # Milvus must be able to retrieve the ingested text by doc_id filter.
    # anns_field="dense": chunks_v1 carries dense + sparse (BM25 function);
    # the search request must name its vector field explicitly.
    query_vec = embed_texts(["年假天数按司龄递增，如何申请年假？"])[0]
    hits = _search_with_retry(
        milvus_ready, query_vec, filter_expr=f"doc_id == {result.doc_id}"
    )
    assert hits and hits[0], "milvus search found no chunk for the ingested md doc"
    assert any("年假" in hit["entity"]["text"] for hit in hits[0])


def test_b_reingest_is_idempotent(pg_ready):
    from services.ingest.writer import ingest_file

    path = SAMPLES / "employee-handbook-leave.md"
    first = ingest_file(path)
    before = _pg_documents_count()
    second = ingest_file(path)
    after = _pg_documents_count()

    assert second.doc_id == first.doc_id, "same content must resolve to the same doc"
    assert before == after, "re-ingest created a new documents row"
    digest = _sha256(path.read_bytes())
    rows = _pg_query("SELECT count(*) FROM documents WHERE content_hash = %s", (digest,))
    assert rows[0][0] == 1, "content_hash must map to exactly one documents row"


def test_c_table_pdf_yields_table_chunk_with_heading_path(pg_ready, tmp_path):
    from scripts.gen_samples import write_table_pdf
    from services.common.pg import active_chunks_by_doc
    from services.ingest.writer import ingest_file

    marker = _unique_text("pdf-table")
    path = tmp_path / "expense-policy.pdf"
    write_table_pdf(path, marker)
    result = ingest_file(path)
    assert result.doc_id > 0

    rows = active_chunks_by_doc(result.doc_id, int(time.time()))
    tables = [
        r for r in rows if (r["meta_jsonb"] or {}).get("kind") == "table"
    ]
    assert tables, "no kind=table chunk produced from the pdf"
    assert any(t["meta_jsonb"]["heading_path"] for t in tables), (
        "table chunk must carry a non-empty heading_path"
    )


def test_d_ollama_unreachable_prefix_empty_but_ingest_succeeds(pg_ready, monkeypatch, tmp_path):
    from services.common.pg import active_chunks_by_doc
    from services.ingest.writer import ingest_file

    monkeypatch.setattr(settings, "OLLAMA_BASE", "http://127.0.0.1:1")  # dead port
    marker = _unique_text("dead-ollama")
    path = tmp_path / "degraded-notes.txt"
    path.write_text(
        f"{marker} 背景说明：本说明由降级测试自动生成。\n\n"
        "申请流程：员工在 OA 系统提交请假申请，直属上级审批后生效。\n\n"
        "补假规则：法定节假日与年假重合时，年假自动顺延。",
        encoding="utf-8",
    )

    result = ingest_file(path)
    assert result.doc_id > 0, "degraded Ollama must not block ingest"
    assert result.prefix == "", "unreachable Ollama must degrade to an empty prefix"
    assert result.n_chunk_prefixed == 0, "dead Ollama must yield zero chunk prefixes"
    # flagged 与 filled 是两个计数：死 Ollama 下 flagged 照常统计、filled 必为 0
    assert result.n_chunk_flagged >= 1, "heuristics must still count flagged chunks"
    assert result.n_chunk_flagged >= result.n_chunk_prefixed, "filled <= flagged always"
    rows = active_chunks_by_doc(result.doc_id, int(time.time()))
    assert rows, "degraded run produced no chunks"


def test_e_txt_sample_produces_para_blocks_with_empty_heading_path(pg_ready, tmp_path):
    from services.common.pg import active_chunks_by_doc
    from services.ingest.writer import ingest_file

    marker = _unique_text("txt-para")
    path = tmp_path / "plain-notes.txt"
    path.write_text(
        f"{marker} 第一段：公司班车路线自 2026 年 3 月起调整。\n\n"
        "第二段：班车早高峰每十五分钟一班，晚高峰每二十分钟一班。\n\n"
        "第三段：站点调整详见行政部公告。",
        encoding="utf-8",
    )
    result = ingest_file(path)
    rows = active_chunks_by_doc(result.doc_id, int(time.time()))
    assert rows
    kinds = {(r["meta_jsonb"] or {}).get("kind") for r in rows}
    assert kinds == {"para"}, f"txt must parse to plain paragraphs, got {kinds}"
    assert any(not (r["meta_jsonb"] or {}).get("heading_path") for r in rows), (
        "txt has no headings, so heading_path may be empty"
    )


def test_f_unknown_extension_rejected_with_no_residue(pg_ready, milvus_ready, tmp_path):
    from services.ingest.parse import UnknownFormatError
    from services.ingest.writer import embed_texts, ingest_file

    marker = _unique_text("reject-bin")
    payload = f"{marker} not a document\n\x00\x01\x02".encode("utf-8")
    path = tmp_path / "malformed.bin"
    path.write_bytes(payload)

    with pytest.raises(UnknownFormatError):
        ingest_file(path)

    # PG: nothing written — no documents row carries this content hash.
    rows = _pg_query(
        "SELECT count(*) FROM documents WHERE content_hash = %s", (_sha256(payload),)
    )
    assert rows[0][0] == 0, "rejected file left a PG documents row behind"

    # Milvus: nothing written either — scan all texts for the unique marker.
    vec = embed_texts([marker])[0]
    hits = _search_with_retry(milvus_ready, vec, limit=10)
    texts = [h["entity"]["text"] for batch in hits for h in batch]
    assert not any(marker in t for t in texts), "rejected file leaked into Milvus"


def test_g_milvus_target_failure_marks_pending_reindex(pg_ready, monkeypatch, tmp_path):
    """Ruling 3, real degradation: a failing Milvus target must NOT crash the
    run — PG stays truthful and the document flips to status=2 (pending_reindex)
    with an audit row, so the reconcile job can re-sync it."""
    from services.common.pg import STATUS_PENDING_REINDEX, active_chunks_by_doc
    from services.ingest.writer import ingest_file

    monkeypatch.setattr(settings, "MILVUS_TARGETS", "http://127.0.0.1:1")  # dead port
    marker = _unique_text("pending-reindex")
    path = tmp_path / "reindex-notes.txt"
    path.write_text(
        f"{marker} 对账说明：本文件用于验证 Milvus 目标失败时的 pending_reindex 标记。\n\n"
        "对账机制：PG 为事实源，Milvus 为派生态，失败文档由对账任务重新同步。",
        encoding="utf-8",
    )

    result = ingest_file(path)
    assert result.doc_id > 0, "PG truth must survive a Milvus target failure"
    assert result.status == "pending_reindex"
    assert result.targets_failed == ["http://127.0.0.1:1"]
    assert active_chunks_by_doc(result.doc_id, int(time.time())), "chunks must exist in PG"

    status_rows = _pg_query("SELECT status FROM documents WHERE id = %s", (result.doc_id,))
    assert status_rows[0][0] == STATUS_PENDING_REINDEX, "documents.status must be 2"
    audit_rows = _pg_query(
        "SELECT count(*) FROM audit_log WHERE action = 'document.pending_reindex'"
        " AND target = %s",
        (str(result.doc_id),),
    )
    assert audit_rows[0][0] == 1, "pending_reindex must leave an audit row"


def test_h_version_switch_keeps_both_versions_evidence(pg_ready, tmp_path):
    """Final-review Important #4: evidence object keys carry the version_id
    segment, so re-ingesting changed content under the same source_uri opens
    v2 WITHOUT overwriting v1's MinIO evidence — every version's
    evidence_refs must keep pointing at live objects."""
    from services.ingest.writer import EVIDENCE_BUCKET, _minio_client, ingest_file

    marker = _unique_text("evidence-v")
    src_uri = f"test://{marker}/evidence-notes.md"

    v1_path = tmp_path / "evidence-notes.md"
    v1_path.write_text(
        f"{marker} 第一版：星尘-7 数据同步服务默认最多重试 5 次。\n\n"
        "退避策略：重试间隔固定 200ms。",
        encoding="utf-8",
    )
    r1 = ingest_file(v1_path, source_uri=src_uri)
    assert r1.status == "created"

    v2_path = tmp_path / "evidence-notes-v2.md"
    v2_path.write_text(
        f"{marker} 第二版：星尘-7 数据同步服务默认最多重试 8 次。\n\n"
        "新增熔断策略：连续失败三次后暂停同步五分钟。",
        encoding="utf-8",
    )
    r2 = ingest_file(v2_path, source_uri=src_uri)
    assert r2.status == "updated", "changed content under one uri must switch versions"
    assert r2.doc_id == r1.doc_id, "version switch stays on the same document"

    versions = _pg_query(
        "SELECT version, id, evidence_refs FROM document_versions "
        "WHERE doc_id = %s AND version <= 2 ORDER BY version",
        (r1.doc_id,),
    )
    assert [v for v, _, _ in versions] == [1, 2], "v1 and v2 rows must both exist"

    client = _minio_client()
    seen_keys: dict[int, list[str]] = {}
    for version, version_id, refs in versions:
        assert len(refs) == 2, f"v{version} must record original + parsed keys"
        assert all(f"/{version_id}/" in key for key in refs), (
            f"v{version} keys must be scoped to its version_id {version_id}, got {refs}"
        )
        seen_keys[version] = list(refs)
        for key in refs:  # BOTH versions' objects exist — nothing was overwritten
            stat = client.stat_object(EVIDENCE_BUCKET, key)
            assert stat.size > 0, f"v{version} evidence object {key} is empty"

    assert set(seen_keys[1]).isdisjoint(seen_keys[2]), (
        "v1 and v2 must occupy distinct object keys"
    )


def test_i_cli_exit_code_is_one_on_any_failure(monkeypatch, tmp_path, capsys):
    """Final-review Important #5: the CLI's exit code must be honest — ANY
    batch failure (including the by-design malformed.bin format rejection)
    exits 1, while the batch itself still completes and prints the summary."""
    import services.ingest.cli as cli
    from services.ingest.writer import IngestResult

    monkeypatch.setattr(cli.pg, "ensure_schema", lambda: None)
    monkeypatch.setattr(cli, "ensure_milvus_targets", lambda: [])

    def fake_batch(batch, **kwargs):
        docs, failures = [], []
        for path in batch:
            if path.suffix == ".bin":  # malformed.bin-style rejection
                failures.append((str(path), "rejected: unknown extension"))
            else:
                docs.append(IngestResult(1, str(path), "created", 1, "", {}, []))
        return {
            "docs": docs,
            "counts": {"created": len(docs)},
            "failures": failures,
            "timings": {},
            "chunks_written": len(docs),
            "chunks_prefixed": 0,  # ingest_batch contract gained tier-2 stats
            "chunks_flagged": 0,
        }

    monkeypatch.setattr(cli, "ingest_batch", fake_batch)

    good = tmp_path / "good.txt"
    good.write_text("ok", encoding="utf-8")
    bad = tmp_path / "malformed.bin"
    bad.write_bytes(b"\x00\x01")

    assert cli.main(["--paths", str(good)]) == 0, "clean batch exits 0"
    summary = capsys.readouterr().out
    assert "chunks written  :" in summary, "summary must list chunks written"
    assert "chunks prefixed : 0 flagged / 0 filled" in summary, (
        "summary must report tier-2 flagged and filled counts"
    )
    assert cli.main(["--paths", str(bad), str(good)]) == 1, (
        "partial failure (rejected alongside ingested) must exit 1"
    )
    assert cli.main(["--paths", str(bad)]) == 1, "all-failed batch still exits 1"
