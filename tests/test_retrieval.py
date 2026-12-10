"""Retrieval core tests (Task 7): hybrid dense+BM25 search -> RRF -> ACL
pushdown -> cross-encoder rerank with timeout degradation.

Self-contained by design: the Task 6 sample corpus (12 docs / 56 chunks) is
wiped whenever the full suite runs (test_pg_schema TRUNCATEs PG,
test_milvus_schema drops chunks_v1 — the residue side is healed operationally
by the Task 9 reconcile job; test_f's budget precondition was made
self-contained in Task 9 as well), so every test here ingests its own
unique-content documents via services.ingest.writer.ingest_file (uuid4
markers inside the content keep the sha256 idempotency gate from skipping)
and only then retrieves against the live stack.

The three fixture documents share one module-scoped ingest (one Ollama prefix
call + one embed pass each):

    docA  public, current (expired_at NULL)    -> relevance (a) + NULL-visible (d)
    docB  public, PRE-EXPIRED, same topic      -> expired-invisible (d)
    docC  acl_labels=['groupB'] only           -> ACL isolation (c)

docA/docB share their topic vocabulary on purpose: without the time template
both would answer the same query, so (d) pins the NULL-template ruling
behaviorally rather than vacuously.

Discipline: unreachable infra FAILs by default, SKIPs under --skip-infra.
"""

import os
import time
import uuid
from types import SimpleNamespace

import pytest

from services.common.settings import settings

EMBED_SVC_HOST = os.environ.get("EMBED_SVC_TEST_BASE", "http://127.0.0.1:8001")
RERANK_SVC_HOST = os.environ.get("RERANK_SVC_TEST_BASE", "http://127.0.0.1:8003")
OLLAMA_HOST = "http://127.0.0.1:11434"
COLLECTION = "chunks_v1"

Q_KEY = "QKD-A77 网关的会话密钥多久轮换一次？"
Q_BLUE = "蓝鲸计划 B 组的预算评审会议是什么时候？"


@pytest.fixture(scope="module", autouse=True)
def host_endpoints():
    """Point settings at the host-published endpoints for the whole module."""
    saved = (settings.EMBED_SVC_BASE, settings.RERANK_SVC_BASE, settings.OLLAMA_BASE)
    settings.EMBED_SVC_BASE = EMBED_SVC_HOST
    settings.RERANK_SVC_BASE = RERANK_SVC_HOST
    settings.OLLAMA_BASE = OLLAMA_HOST
    yield
    settings.EMBED_SVC_BASE, settings.RERANK_SVC_BASE, settings.OLLAMA_BASE = saved


@pytest.fixture(scope="module", autouse=True)
def milvus_collection_ready(request):
    """Writer startup discipline: chunks_v1 exists before any test writes."""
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


def _wait_service(name: str, base: str, seconds: float = 120.0) -> None:
    import httpx

    deadline = time.monotonic() + seconds
    last = "never dialed"
    while time.monotonic() < deadline:
        try:
            with httpx.Client(trust_env=False, timeout=5.0) as client:
                r = client.get(f"{base}/healthz")
            body = r.json()
            last = f"healthz {r.status_code}: {body}"
            if r.status_code == 200 and body.get("ready"):
                return
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    pytest.fail(f"{name} not ready at {base}: {last}")


def _wait_model_services(seconds: float = 120.0) -> None:
    _wait_service("embed-svc", settings.EMBED_SVC_BASE, seconds)
    _wait_service("rerank-svc", settings.RERANK_SVC_BASE, seconds)


@pytest.fixture(scope="module", autouse=True)
def model_services_ready(request, host_endpoints):
    try:
        _wait_model_services()
    except pytest.fail.Exception:
        if request.config.getoption("--skip-infra"):
            pytest.skip("embed-svc / rerank-svc not ready")
        raise


def _wait_visible(milvus_ready, doc_id: int, *, seconds: float = 30.0) -> None:
    """Growing-segment visibility lag right after an insert: poll until the
    doc's rows are queryable instead of flaking on a one-shot search."""
    deadline = time.monotonic() + seconds
    last = 0
    while time.monotonic() < deadline:
        try:
            rows = milvus_ready.query(
                COLLECTION, filter=f"doc_id == {doc_id}", output_fields=["count(*)"]
            )
            last = int(rows[0]["count(*)"])
            if last > 0:
                return
        except Exception:
            pass
        time.sleep(1.0)
    pytest.fail(f"doc {doc_id} not visible in milvus within {seconds}s (count={last})")


@pytest.fixture(scope="module")
def _corpus_cache() -> dict:
    """Module-level one-shot ingest: function-scoped fixtures (milvus_ready /
    pg_ready) cannot be requested from a module-scoped fixture, so `corpus`
    below caches its result here and later tests in the module reuse it."""
    return {}


@pytest.fixture
def corpus(_corpus_cache, tmp_path, milvus_ready, pg_ready):
    """Ingest the three unique-content fixture docs (once per module), wait
    for Milvus visibility, then hand back their doc_ids."""
    if _corpus_cache:
        return SimpleNamespace(**_corpus_cache)

    from services.ingest.writer import ingest_file

    base = tmp_path
    run = uuid.uuid4().hex[:12]
    now = int(time.time())

    doc_a_path = base / "qkd-manual-current.md"
    doc_a_path.write_text(
        f"# QKD-A77 量子加密网关运维手册\n\n"
        f"文档编号 DOC-{run}-A。\n\n"
        f"## 密钥轮换机制\n\n"
        f"QKD-A77 网关的会话密钥默认每 300 秒轮换一次；检测到链路扰动时立即触发"
        f"强制轮换，轮换期间业务不中断，密钥落地日志保留 180 天。\n\n"
        f"## 对账要求\n\n"
        f"运维平台每日与密管系统对账一次，差异超过三条时触发告警并冻结新密钥下发。\n",
        encoding="utf-8",
    )
    doc_b_path = base / "qkd-manual-expired.md"
    doc_b_path.write_text(
        f"# QKD-A77 量子加密网关运维手册（2025 旧版）\n\n"
        f"文档编号 DOC-{run}-B。\n\n"
        f"## 密钥轮换机制\n\n"
        f"QKD-A77 网关的会话密钥默认每 600 秒轮换一次（旧版规定，已废止）。\n",
        encoding="utf-8",
    )
    doc_c_path = base / "bluewhale-groupb.md"
    doc_c_path.write_text(
        f"# 蓝鲸计划 B 组简报\n\n"
        f"文档编号 DOC-{run}-C。\n\n"
        f"蓝鲸计划 B 组的预算评审定于每月第二个周二召开，会议由财务部主持，"
        f"纪要仅对 B 组成员开放。\n",
        encoding="utf-8",
    )

    result_a = ingest_file(doc_a_path)  # current, expired_at NULL (default)
    result_b = ingest_file(
        doc_b_path, effective_at=now - 7200, expired_at=now - 3600
    )  # pre-expired window
    result_c = ingest_file(
        doc_c_path, acl_domain="groupB", acl_labels=["groupB"]
    )

    for result in (result_a, result_b, result_c):
        assert result.doc_id > 0, f"ingest produced no doc for {result.source_uri}"
        assert result.targets_failed == [], f"milvus write failed for {result.source_uri}"
        _wait_visible(milvus_ready, result.doc_id)

    _corpus_cache.update(
        doc_a=result_a.doc_id, doc_b=result_b.doc_id, doc_c=result_c.doc_id
    )
    return SimpleNamespace(**_corpus_cache)


# --------------------------------------------------------------------------- #
# Unit pins (no infra): the load-bearing rulings, at the string level
# --------------------------------------------------------------------------- #


def test_time_filter_template_pins_null_arm():
    """Ruling 1 (load-bearing): Milvus treats NULL comparisons as non-matching,
    so the template MUST carry the IS NULL arm or every current-version row
    (expired_at NULL) is silently dropped."""
    from services.rag_api.retrieval import build_time_filter

    expr = build_time_filter(1700000000)
    assert "(status == 1)" in expr
    assert "(effective_at <= 1700000000)" in expr
    assert "(expired_at IS NULL)" in expr
    assert "(1700000000 < expired_at)" in expr


def test_acl_filter_quotes_group_names():
    """Group names reach a Milvus expression verbatim — quotes must be escaped
    or a crafted label is an expression-injection vector."""
    from services.rag_api.retrieval import acl_filter

    assert acl_filter(["groupA"]) == 'array_contains_any(acl_labels, ["groupA"])'
    assert '\\"' in acl_filter(['a"b']), "embedded double quote must be escaped"


# --------------------------------------------------------------------------- #
# Live-stack retrieval tests (a)-(e)
# --------------------------------------------------------------------------- #


def test_a_chinese_query_hits_relevant_chunk_in_top5(corpus):
    from services.rag_api.retrieval import retrieve

    result = retrieve(Q_KEY, ["public"], top_k=5)
    assert result.chunks, "retrieval returned nothing at all"
    top_ids = [c.doc_id for c in result.chunks[:5]]
    assert corpus.doc_a in top_ids, f"doc_a {corpus.doc_a} not in top-5: {top_ids}"


def test_b_fail_closed_empty_groups_returns_empty_without_queries(corpus, monkeypatch):
    """Ruling 2: user_groups=[] -> [] WITHOUT any embed or Milvus call."""
    import services.rag_api.retrieval as retrieval

    calls = {"milvus": 0, "embed": 0}

    def spy_hybrid(*args, **kwargs):
        calls["milvus"] += 1
        return []

    def spy_embed(query):
        calls["embed"] += 1
        return [0.0] * 512

    monkeypatch.setattr(retrieval, "_hybrid_search", spy_hybrid)
    monkeypatch.setattr(retrieval, "_embed_query", spy_embed)

    result = retrieval.retrieve(Q_KEY, [], top_k=5)
    assert result.chunks == []
    assert result.degraded is False
    assert calls == {"milvus": 0, "embed": 0}, "fail-closed must not touch embed or milvus"


def test_c_group_a_cannot_see_group_b_only_chunk(corpus):
    from services.rag_api.retrieval import retrieve

    result_a = retrieve(Q_BLUE, ["groupA"], top_k=5)
    assert corpus.doc_c not in [c.doc_id for c in result_a.chunks], (
        "groupA query must not see the groupB-only doc"
    )

    # Positive control: the SAME query under groupB finds it — the groupA
    # absence is the ACL filter, not a corpus/indexing problem.
    result_b = retrieve(Q_BLUE, ["groupB"], top_k=5)
    assert corpus.doc_c in [c.doc_id for c in result_b.chunks]


def test_d_expired_chunk_invisible_current_chunk_visible(corpus):
    """Ruling 1 pinned behaviorally: same query, docB (expired_at in the past)
    is filtered out while docA (expired_at NULL = current) stays visible."""
    from services.rag_api.retrieval import retrieve

    result = retrieve(Q_KEY, ["public"], top_k=5)
    ids = [c.doc_id for c in result.chunks]
    assert corpus.doc_b not in ids, f"pre-expired doc {corpus.doc_b} leaked: {ids}"
    assert corpus.doc_a in ids, f"current doc {corpus.doc_a} must stay visible: {ids}"


def test_e_rerank_timeout_degrades_to_rrf_order_and_counts(corpus, monkeypatch):
    """R10: rerank timeout -> results still returned in fused RRF order,
    degraded=True, degradation counter incremented."""
    import services.rag_api.retrieval as retrieval

    before = retrieval.degradation_count
    monkeypatch.setattr(settings, "RERANK_TIMEOUT_S", 0.001)  # fires instantly

    result = retrieval.retrieve(Q_KEY, ["public"], top_k=5)
    assert result.chunks, "degraded path must still return results"
    assert result.degraded is True
    assert retrieval.degradation_count == before + 1, "degradation counter must increment"

    # Degraded order == server-side RRF order (same query, same fusion params).
    fused = retrieval._hybrid_search(
        retrieval._get_client(),
        Q_KEY,
        retrieval._embed_query(Q_KEY),
        f"{retrieval.build_time_filter()} && {retrieval.acl_filter(['public'])}",
        limit=20,
    )
    assert [c.id for c in result.chunks] == [h["id"] for h in fused[: len(result.chunks)]], (
        "degraded response must preserve the fused RRF order"
    )


def test_f_rerank_budget_caps_input_and_result(corpus, monkeypatch):
    """rerank_candidates is a hard budget: the rerank call receives AT MOST
    that many texts even when top_k asks for more, and a successful rerank
    returns at most min(top_k, rerank_candidates) entries. Candidates beyond
    the budget are dropped — never padded with raw RRF scores (that would mix
    two score scales in one ranked list). Degraded/skip paths are not
    budget-capped: they cost no rerank work and honor top_k fully.

    Budget 2 (not the old 5): this test must be SELF-CONTAINED on a wiped
    stack (Task 9 — the known test_milvus_schema drop + test_pg_schema
    TRUNCATE leaves only docA's 3 public chunks as the candidate pool, which
    made the old `> 5` precondition unsatisfiable in full-suite order). The
    pinned behavior is unchanged: top_k=10 still asks for more than the
    budget, the budget caps the rerank input and the result, and one
    candidate beyond the budget is dropped."""
    import services.rag_api.retrieval as retrieval

    seen: dict[str, list] = {"texts": [], "fused": []}
    real_hybrid = retrieval._hybrid_search

    def spy_rerank(query, texts, *, timeout):
        seen["texts"] = list(texts)
        # Best-first (score-descending, per the _rerank contract) ranking that
        # REVERSES the fused order: last fused index first with the highest
        # score, so the rerank order is distinguishable from the fused order
        # it came in as.
        n = len(texts)
        return [(i, 0.5 + i * 0.1) for i in range(n - 1, -1, -1)]

    def spy_hybrid(client, query, vec, expr, *, limit):
        fused = real_hybrid(client, query, vec, expr, limit=limit)
        seen["fused"] = list(fused)
        return fused

    monkeypatch.setattr(retrieval, "_hybrid_search", spy_hybrid)
    monkeypatch.setattr(retrieval, "_rerank", spy_rerank)

    result = retrieval.retrieve(Q_KEY, ["public"], top_k=10, rerank_candidates=2)

    assert result.degraded is False
    assert len(seen["fused"]) > 2, "fixture corpus must offer more candidates than the budget"
    assert len(seen["texts"]) == 2, "rerank must receive exactly the budgeted 2 texts"
    assert len(result.chunks) == 2, "result truncates at the rerank budget, not top_k"

    # The result IS the rerank output over the budgeted subset: fused order
    # reversed, carrying the spy's scores (no raw-RRF padding entries).
    assert [c.id for c in result.chunks] == [h["id"] for h in seen["fused"][:2][::-1]]
    assert [c.score for c in result.chunks] == pytest.approx([0.6, 0.5])


def test_g_empty_acl_labels_row_invisible_for_any_group(milvus_ready):
    """Final-review Important #6 (plan Review Focus #2 pinned behaviorally):
    fail-closed ACL is not just the empty-user_groups early return — a Milvus
    row with acl_labels=[] matches NO array_contains_any group filter, so it
    is invisible under ANY user_groups, while a sibling row carrying a proper
    label under the same query stays visible (the guard is non-vacuous).

    Rows are hand-inserted raw, mirroring the sanctioned orphan-construction
    pattern of tests/test_delete_reconcile.py — but with REAL query-family
    embeddings, so the fused RRF list provably carries both rows (a dummy
    dense vector would rank them out of the candidate pool and the pin would
    test nothing). A time-filter-only pool check pins that membership first;
    the two rows are text/vector/time identical, ONLY acl_labels differs — so
    whatever disappears under the ACL expr is the ACL filter's doing."""
    import services.rag_api.retrieval as retrieval

    marker = f"EMPTYACL-{uuid.uuid4().hex[:12]}"
    text = f"{marker}：机密轮换周期说明，该机密的轮换周期为每 300 秒一次。"
    now = int(time.time())
    base = int(time.time() * 1000)  # far above any local PG chunk identity
    empty_id, labeled_id = base, base + 1
    rows = [
        {
            "id": row_id,
            "text": text,
            "dense": retrieval._embed_query(text),  # writer-equivalent vector
            "doc_id": row_id,
            "version_id": 1,
            "acl_labels": labels,
            "acl_domain": "public",
            "effective_at": now - 60,
            "expired_at": None,  # open-ended current version (ruling 4)
            "status": 1,
        }
        for row_id, labels in ((empty_id, []), (labeled_id, ["public"]))
    ]
    milvus_ready.insert(COLLECTION, rows)
    milvus_ready.flush(COLLECTION)
    try:
        _wait_visible(milvus_ready, empty_id)
        _wait_visible(milvus_ready, labeled_id)

        query = f"{marker} 的轮换周期是什么？"
        query_vec = retrieval._embed_query(query)

        # Candidate-pool proof: with the ACL expr removed (time filter only),
        # BOTH rows surface — the empty-label row IS searchable and the next
        # assertions cannot pass vacuously.
        pool = retrieval._hybrid_search(
            milvus_ready, query, query_vec, retrieval.build_time_filter(), limit=10
        )
        pool_ids = [hit["id"] for hit in pool]
        assert empty_id in pool_ids and labeled_id in pool_ids, (
            f"fixture rows must be in the time-filtered candidate pool: {pool_ids}"
        )

        for groups in (["public"], ["groupA"], ["不存在的组"]):
            result = retrieval.retrieve(query, groups, top_k=10)
            ids = [c.id for c in result.chunks]
            assert empty_id not in ids, f"acl_labels=[] row leaked for groups={groups}"
            if groups == ["public"]:
                assert labeled_id in ids, (
                    f"sibling row with a proper label must stay visible: {ids}"
                )
    finally:
        milvus_ready.delete(COLLECTION, filter=f"id in [{empty_id}, {labeled_id}]")


# --------------------------------------------------------------------------- #
# services/common/ollama.py (Task 7 deliverable; generation wires it in Task 8)
# --------------------------------------------------------------------------- #


def test_ollama_client_satisfies_chat_client_protocol():
    from services.common.ollama import ChatClient, OllamaClient

    assert isinstance(OllamaClient(), ChatClient)


def test_ollama_client_chat_raises_on_dead_endpoint():
    from services.common.ollama import OllamaClient

    client = OllamaClient(base_url="http://127.0.0.1:1", timeout=2.0)
    with pytest.raises(Exception):
        client.chat([{"role": "user", "content": "hi"}])


def test_ollama_client_chat_returns_content_from_live_ollama():
    """Dial the real host Ollama once: POST /api/chat, stream=False, read
    .message.content. Skips (instead of failing) when Ollama is down — nothing
    else in the suite hard-requires Ollama, and ingest degrades without it."""
    import httpx as _httpx

    from services.common.ollama import OllamaClient

    client = OllamaClient(timeout=60.0)
    try:
        out = client.chat([{"role": "user", "content": "用一个词回答：天空是什么颜色？"}])
    except _httpx.HTTPError as exc:
        pytest.skip(f"ollama unreachable at {client.base_url}: {exc}")
    assert isinstance(out, str) and out.strip()
