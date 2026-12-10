"""E2E API tests (Task 8): FastAPI TestClient over the LIVE stack.

Pipeline per test: live ingest (unique uuid4 content, full suite wipes DB
state) -> live retrieve() inside POST /query -> generation.

Mock discipline (controller ruling): the ONLY sanctioned mock is the
ChatClient boundary.
- (e) wraps the REAL OllamaClient in a pass-through recording spy — the model
  call is live, we just assert the payload at the boundary.
- (d) substitutes a scripted client at the same boundary because a live LLM
  cannot be made to emit a forged citation [99] deterministically; retrieval
  stays live, so the full API wiring (200-not-500, degraded flag, retry count)
  is pinned.
Everything else (ingest, embed, milvus, rerank, retrieval) is live.

skipif: (a)(b)(e) need host Ollama with qwen3:8b; environments without it skip
(plan Step 4). (c) needs Ollama DEAD and (d) uses the scripted client, so they
run wherever the retrieval stack runs.

Discipline: unreachable infra FAILs by default, SKIPs under --skip-infra.
"""

import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from services.common.settings import settings

EMBED_SVC_HOST = os.environ.get("EMBED_SVC_TEST_BASE", "http://127.0.0.1:8001")
RERANK_SVC_HOST = os.environ.get("RERANK_SVC_TEST_BASE", "http://127.0.0.1:8003")
OLLAMA_HOST = os.environ.get("OLLAMA_TEST_BASE", "http://127.0.0.1:11434")
OLLAMA_DEAD = "http://127.0.0.1:1"  # nothing listens on port 1
COLLECTION = "chunks_v1"

Q_RETRY = "星尘-7 数据同步服务默认最多重试几次？"
Q_CAKE = "戚风蛋糕的烤箱温度应该设定多少度？"
HISTORY = [
    {"role": "user", "content": "我们刚才在聊星尘-7 这个系统。"},
    {"role": "assistant", "content": "好的，星尘-7 是一套数据同步服务。"},
]


def _probe_ollama(base: str, seconds: float = 3.0) -> bool:
    try:
        with httpx.Client(trust_env=False, timeout=seconds) as client:
            return client.get(f"{base}/api/tags").status_code == 200
    except Exception:
        return False


OLLAMA_UP = _probe_ollama(OLLAMA_HOST)
requires_ollama = pytest.mark.skipif(
    not OLLAMA_UP, reason=f"host Ollama unreachable at {OLLAMA_HOST}"
)


class SpyChat:
    """Pass-through spy at the ChatClient boundary: records, then delegates to
    the REAL client (the sanctioned seam of test (e) — everything stays live)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.calls: list[list[dict]] = []
        self.option_calls: list[dict | None] = []

    def chat(self, messages: list[dict], *, options: dict | None = None) -> str:
        self.calls.append([dict(m) for m in messages])
        self.option_calls.append(options)
        return self.inner.chat(messages, options=options)


class ScriptedChat:
    """Fake ChatClient for (d): deterministic forged-citation answers."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], *, options: dict | None = None) -> str:
        self.calls.append([dict(m) for m in messages])
        if not self.responses:
            raise AssertionError("unexpected extra chat call (retry must fire at most once)")
        return self.responses.pop(0)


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


def _wait_gone(milvus_ready, doc_id: int, *, seconds: float = 30.0) -> None:
    """Mirror of _wait_visible for the delete path (Task 9): poll until the
    doc's rows leave the collection instead of flaking on a one-shot query."""
    deadline = time.monotonic() + seconds
    last = -1
    while time.monotonic() < deadline:
        try:
            rows = milvus_ready.query(
                COLLECTION, filter=f"doc_id == {doc_id}", output_fields=["count(*)"]
            )
            last = int(rows[0]["count(*)"])
            if last == 0:
                return
        except Exception:
            pass
        time.sleep(1.0)
    pytest.fail(f"doc {doc_id} still present in milvus after delete (count={last})")


@pytest.fixture(scope="module")
def _corpus_cache() -> dict:
    return {}


@pytest.fixture
def corpus(_corpus_cache, tmp_path, milvus_ready, pg_ready):
    """One-shot ingest of two unique-content public docs + visibility wait."""
    if _corpus_cache:
        return SimpleNamespace(**_corpus_cache)

    from services.ingest.writer import ingest_file

    run = uuid.uuid4().hex[:12]

    doc_a_path = tmp_path / "stardust7-retry-policy.md"
    doc_a_path.write_text(
        f"# 星尘-7 数据同步服务运维手册\n\n"
        f"文档编号 DOC-{run}-A。\n\n"
        f"## 重试策略\n\n"
        f"星尘-7 数据同步服务在同步失败时默认最多重试 5 次；重试采用指数退避，"
        f"初始间隔 200 毫秒；重试全部失败后写入死信队列并触发告警。\n",
        encoding="utf-8",
    )
    doc_b_path = tmp_path / "stardust7-monitoring.md"
    doc_b_path.write_text(
        f"# 星尘-7 监控与告警说明\n\n"
        f"文档编号 DOC-{run}-B。\n\n"
        f"星尘-7 的同步延迟 P99 低于 2 秒视为正常；连续三个周期超标时升级为"
        f"P2 告警并通知值班工程师。\n",
        encoding="utf-8",
    )

    results = [ingest_file(p) for p in (doc_a_path, doc_b_path)]
    for result in results:
        assert result.doc_id > 0, f"ingest produced no doc for {result.source_uri}"
        assert result.targets_failed == [], f"milvus write failed for {result.source_uri}"
        _wait_visible(milvus_ready, result.doc_id)

    _corpus_cache.update(
        docs=[r.doc_id for r in results], doc_a=results[0].doc_id, doc_b=results[1].doc_id
    )
    return SimpleNamespace(**_corpus_cache)


@pytest.fixture
def api_client():
    from services.rag_api.app import app

    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()


def _universe(question: str, groups: list[str], top_k: int = 10) -> set[int]:
    """Live retrieval result set for the SAME question (top_k=10: a superset
    of the API's top-5 from the same deterministic fused+reranked list, so the
    citation-membership assertion tolerates boundary ties)."""
    from services.rag_api.retrieval import retrieve

    return {c.id for c in retrieve(question, groups, top_k=top_k).chunks}


# --------------------------------------------------------------------------- #
# (a) cited answer from the live stack
# --------------------------------------------------------------------------- #


@requires_ollama
def test_a_query_returns_answer_with_valid_citations(corpus, api_client):
    response = api_client.post(
        "/query", json={"question": Q_RETRY, "user_groups": ["public"]}
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert isinstance(body["answer"], str) and body["answer"].strip()
    assert body["citations"], "expected a cited answer for an in-corpus question"

    # degraded is a merged flag (guard OR rerank-fallback) and the rerank
    # budget (1.5s) is genuinely tight on this CPU — R10 degradation is
    # EXPECTED here, so we pin the invariant that matters: a degraded=true
    # response always carries the reason.
    if body["degraded"]:
        assert body["warning"], "degraded=true must come with a warning naming the cause"

    universe = _universe(Q_RETRY, ["public"])
    assert universe, "live retrieval returned nothing for the fixture question"
    for citation in body["citations"]:
        assert set(citation) == {"chunk_id", "doc_id"}
        assert citation["chunk_id"] in universe, (
            f"cited chunk {citation} outside retrieval result set {sorted(universe)}"
        )


# --------------------------------------------------------------------------- #
# (b) corpus-absent question -> 信息不足, not fabrication
# --------------------------------------------------------------------------- #


@requires_ollama
def test_b_corpus_absent_question_returns_insufficient(corpus, api_client):
    from services.rag_api.generation import normalize_answer

    response = api_client.post(
        "/query", json={"question": Q_CAKE, "user_groups": ["public"]}
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert normalize_answer(body["answer"]) == "信息不足"
    assert body["citations"] == []
    # Same invariant as (a): retrieval rerank may legitimately degrade (R10),
    # but any degraded=true response must explain itself.
    if body["degraded"]:
        assert body["warning"]


# --------------------------------------------------------------------------- #
# (c) Ollama unreachable -> 503 检索直出降级
# --------------------------------------------------------------------------- #


def test_c_ollama_unreachable_returns_503_with_retrieval_payload(
    corpus, api_client, monkeypatch
):
    monkeypatch.setattr(settings, "OLLAMA_BASE", OLLAMA_DEAD)

    response = api_client.post(
        "/query", json={"question": Q_RETRY, "user_groups": ["public"]}
    )
    assert response.status_code == 503, response.text
    body = response.json()

    assert body["answer"] is None
    assert body["degraded"] is True
    assert body["error"], "503 body must explain the failure"

    retrieval = body["retrieval"]
    assert retrieval["chunks"], "检索直出: response must embed the retrieval result"
    assert len(retrieval["citations"]) == len(retrieval["chunks"])
    for chunk, citation in zip(retrieval["chunks"], retrieval["citations"]):
        assert set(chunk) == {"id", "doc_id", "text", "score", "acl_domain"}
        assert chunk["text"].strip()
        assert citation == {"chunk_id": chunk["id"], "doc_id": chunk["doc_id"]}


# --------------------------------------------------------------------------- #
# (d) forged citation [99] -> retry once -> degraded=true
# --------------------------------------------------------------------------- #


def test_d_forged_citation_retries_then_flags_degraded(corpus, api_client):
    from services.rag_api.app import app, get_chat_client

    chat = ScriptedChat([
        "根据材料第 [99] 条，默认最多重试 5 次。",
        "仍是第 [99] 条的规定。",
    ])
    app.dependency_overrides[get_chat_client] = lambda: chat

    response = api_client.post(
        "/query", json={"question": Q_RETRY, "user_groups": ["public"]}
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert len(chat.calls) == 2, "guard must retry exactly once at the API layer"
    assert body["answer"] == "仍是第 [99] 条的规定。", "flagged answer is returned, not rejected"
    assert body["degraded"] is True
    assert "99" in (body["warning"] or "")
    assert body["citations"] == []  # no valid refs survive in the forged answer


# --------------------------------------------------------------------------- #
# (e) history flows through to the chat boundary (spy over the LIVE client)
# --------------------------------------------------------------------------- #


@requires_ollama
def test_e_history_reaches_chat_boundary_after_system_prompt(corpus, api_client):
    from services.rag_api.app import app, get_chat_client
    from services.common.ollama import OllamaClient
    from services.rag_api.generation import build_messages

    spy = SpyChat(OllamaClient())
    app.dependency_overrides[get_chat_client] = lambda: spy

    response = api_client.post(
        "/query",
        json={"question": Q_RETRY, "user_groups": ["public"], "history": HISTORY},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"].strip(), "live generation must still answer with history present"

    assert len(spy.calls) >= 1
    messages = spy.calls[0]
    assert messages[:1] == build_messages(Q_RETRY, [])[:1], "system prompt must stay first"
    assert messages[1] == HISTORY[0], "history turn 1 passed through verbatim"
    assert messages[2] == HISTORY[1], "history turn 2 passed through verbatim"
    assert Q_RETRY in messages[-1]["content"], "question lands in the final user turn"


# --------------------------------------------------------------------------- #
# (f) R4 red line at the API boundary (Task 9): after delete_document BOTH
# retrieve() and POST /query return nothing referencing the deleted doc.
# Self-contained doc — the shared corpus stays intact for (a)-(e).
# --------------------------------------------------------------------------- #


def test_f_deleted_document_unreachable_after_delete(
    tmp_path, milvus_ready, pg_ready, api_client
):
    from services.admin.delete import delete_document
    from services.common import pg
    from services.ingest.writer import ingest_file
    from services.rag_api.retrieval import retrieve

    run = uuid.uuid4().hex[:12]
    marker = f"DOC-{run}-F"
    path = tmp_path / "stardust8-sunset.md"
    path.write_text(
        f"# 星尘-8 无人值守站运维说明\n\n"
        f"文档编号 {marker}。\n\n"
        f"## 巡检周期\n\n"
        f"星尘-8 无人值守站的巡检周期为 14 天一次；巡检数据当日回传，"
        f"连续两个周期未回传时触发 P3 告警。\n",
        encoding="utf-8",
    )
    question = "星尘-8 无人值守站的巡检周期是多久？"

    result = ingest_file(path)
    assert result.doc_id > 0, "ingest produced no doc"
    assert result.targets_failed == [], f"milvus write failed: {result.targets_failed}"
    _wait_visible(milvus_ready, result.doc_id)

    with pg.get_pool().connection() as conn:
        deleted_chunk_ids = {
            row[0]
            for row in conn.execute(
                "SELECT id FROM chunks WHERE doc_id = %s", (result.doc_id,)
            ).fetchall()
        }

    # the red line must be non-vacuous: the doc is reachable before the delete
    pre = retrieve(question, ["public"], top_k=10)
    assert result.doc_id in {c.doc_id for c in pre.chunks}, (
        f"fixture doc {result.doc_id} not retrievable before delete"
    )

    deleted = delete_document(result.doc_id)
    assert sorted(deleted.chunk_ids) == sorted(deleted_chunk_ids)
    _wait_gone(milvus_ready, result.doc_id)

    post = retrieve(question, ["public"], top_k=10)
    post_chunk_ids = {c.id for c in post.chunks}
    assert result.doc_id not in {c.doc_id for c in post.chunks}
    assert not (post_chunk_ids & deleted_chunk_ids), (
        f"deleted chunks still retrieved: {sorted(post_chunk_ids & deleted_chunk_ids)}"
    )

    response = api_client.post("/query", json={"question": question, "user_groups": ["public"]})
    assert response.status_code in (200, 503), response.text
    body = response.json()
    citations = (
        body["citations"]
        if response.status_code == 200
        else body["retrieval"]["citations"]
    )
    for citation in citations:
        assert citation["doc_id"] != result.doc_id, (
            f"/query still cites the deleted doc: {citation}"
        )
    if response.status_code == 200:
        assert marker not in body["answer"]
