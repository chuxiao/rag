"""model-svc live-service tests (Task 4): /embed MRL-512 + /rerank cross-encoder.

These tests dial the REAL service brought up by `make up` (docker compose) —
no mocks. model-svc must be built and running:
    cd docker && docker compose up -d --build model-svc

Discipline (tests/conftest.py): unreachable service FAILs by default and
downgrades to SKIP under --skip-infra.

Dial note: services.common.settings.MODEL_SVC_BASE defaults to the
container-network endpoint (http://model-svc:8001) for in-compose callers.
Tests run on the HOST, so they dial the published port 127.0.0.1:8001
(override with MODEL_SVC_TEST_BASE).

Latency baselines (CPU, no GPU) are printed by the two test_latency_* tests;
run with `make test ARGS="-s tests/test_model_svc.py"` to see them. First
container boot downloads weights from the HF mirror into the model-hf-cache
volume; afterwards boots are warm. Poll timeout: MODEL_SVC_WAIT_S (default 120,
raise it for a genuinely first boot, e.g. MODEL_SVC_WAIT_S=1800).
"""

import math
import os
import time

import httpx
import pytest

MODEL_SVC_BASE = os.environ.get("MODEL_SVC_TEST_BASE", "http://127.0.0.1:8001")
WAIT_S = float(os.environ.get("MODEL_SVC_WAIT_S", "120"))
EMBED_DIM = 512  # chunks_v1 dense FLOAT_VECTOR dim (Task 3) = MRL truncation target

# trust_env=False: this Mac has system-level proxy settings that httpx picks up
# for localhost calls (observed: connect refused -> 60s read hang); dial the
# published port directly.
client = httpx.Client(trust_env=False, timeout=120.0)


@pytest.fixture(scope="module")
def svc(request: pytest.FixtureRequest):
    """Wait for model-svc /healthz ready once per module (models are loaded)."""
    deadline = time.monotonic() + WAIT_S
    last_state = "never reached"
    while time.monotonic() < deadline:
        try:
            r = client.get(f"{MODEL_SVC_BASE}/healthz", timeout=5.0)
            body = r.json()
            last_state = f"healthz {r.status_code}: {body}"
            if r.status_code == 200 and body.get("ready"):
                return MODEL_SVC_BASE
            if body.get("load_error"):
                pytest.fail(f"model-svc failed to load models: {body}", pytrace=False)
        except Exception as exc:  # transport error == service down (still starting?)
            last_state = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    message = f"model-svc not ready after {WAIT_S}s at {MODEL_SVC_BASE}: {last_state}"
    if request.config.getoption("--skip-infra"):
        pytest.skip(message)
    pytest.fail(message, pytrace=False)


def _embed(svc: str, texts: list[str], **extra) -> list[list[float]]:
    r = client.post(f"{svc}/embed", json={"texts": texts, **extra}, timeout=120.0)
    assert r.status_code == 200, f"/embed -> {r.status_code}: {r.text[:300]}"
    return r.json()["vectors"]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def test_embed_returns_512_dim_l2_normalized(svc):
    vectors = _embed(svc, ["RAG 检索增强生成：回答问题前先从知识库检索相关依据。"])
    assert len(vectors) == 1
    v = vectors[0]
    norm = _norm(v)
    assert len(v) == EMBED_DIM, f"expected {EMBED_DIM}-dim vector, got {len(v)}"
    assert abs(norm - 1.0) < 1e-3, f"L2 norm {norm} not ~= 1"


def test_embed_is_deterministic(svc):
    text = "Milvus HNSW 索引支持增量插入与删除标记。"
    v1, v2 = _embed(svc, [text]), _embed(svc, [text])
    max_diff = max(abs(a - b) for a, b in zip(v1[0], v2[0]))
    assert max_diff < 1e-6, f"same text gave vectors differing by {max_diff}"


def test_embed_different_texts_differ(svc):
    v1, v2 = _embed(svc, ["如何重置账号密码？"]), _embed(svc, ["公司食堂供应午餐。"])
    cos = sum(a * b for a, b in zip(v1[0], v2[0]))  # both L2-normalized
    assert cos < 0.999, f"different texts are near-identical (cos={cos:.4f})"


def test_embed_batch_matches_single(svc):
    texts = ["权限过滤是硬要求。", "重排只看有权的候选。"]
    batched = _embed(svc, texts)
    assert len(batched) == 2 and all(len(v) == EMBED_DIM for v in batched)
    single = [_embed(svc, [t])[0] for t in texts]
    for b, s in zip(batched, single):
        assert max(abs(x - y) for x, y in zip(b, s)) < 1e-4, "batching changed the embedding"


def test_rerank_ranks_relevant_text_higher(svc):
    query = "如何重置登录密码？"
    irrelevant = "公司食堂每周一至周五 11:30 至 13:30 提供午餐，节假日不开放。"
    relevant = "用户可在登录页点击「忘记密码」，系统向注册邮箱发送重置链接，点击后即可设置新密码。"
    r = client.post(
        f"{svc}/rerank",
        json={"query": query, "texts": [irrelevant, relevant], "top_n": 2},
        timeout=600.0,
    )
    assert r.status_code == 200, f"/rerank -> {r.status_code}: {r.text[:300]}"
    ranked = r.json()
    assert [item["index"] for item in ranked][:1] == [1], (
        f"relevant text (index 1) not ranked first: {ranked}"
    )
    assert ranked[0]["score"] > ranked[1]["score"], f"scores not descending: {ranked}"


def test_rerank_top_n_truncates_and_sorts(svc):
    texts = [f"无关候选 {i}：办公室背景音乐清单第 {i} 项。" for i in range(4)]
    r = client.post(
        f"{svc}/rerank",
        json={"query": "重置密码的步骤", "texts": texts, "top_n": 2},
        timeout=600.0,
    )
    assert r.status_code == 200
    ranked = r.json()
    assert len(ranked) == 2, f"top_n=2 returned {len(ranked)} results"
    scores = [item["score"] for item in ranked]
    assert scores == sorted(scores, reverse=True), f"not sorted desc: {scores}"
    assert {item["index"] for item in ranked} <= set(range(4)), "index out of range"


def test_latency_baseline_single_text_embed(svc):
    """Warm p50/p95 latency of a single-text /embed call (Task 7 fallback input)."""
    _embed(svc, ["预热调用：让权重驻留内存并完成首次编译路径。"])  # warm-up, not timed
    runs_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        _embed(svc, ["企业知识库中权限过滤在检索层完成，重排只看有权的候选。"])
        runs_ms.append((time.perf_counter() - t0) * 1000)
    runs_ms.sort()
    print(
        "\n=== model-svc CPU latency baselines ===\n"
        f"embed single text : p50={runs_ms[2]:.0f} ms  p95={runs_ms[-1]:.0f} ms "
        f"(5 runs, warm, CPU container)"
    )
    assert runs_ms[2] < 60_000, "single-text embed took >60s — CPU baseline unusable"


def test_latency_baseline_rerank_50_texts(svc):
    """Warm p50 latency of /rerank over 50 candidates (Task 7 fallback input)."""
    filler = (
        "会议纪要摘要：本周同步了数据备份策略，并确认了下季度的预算调整方案，"
        "相关附件已归档到共享盘，如需查阅请联系行政助理。"
    )
    texts = [filler + f"（候选 {i}）" for i in range(50)]
    warmup = client.post(
        f"{svc}/rerank",
        json={"query": "重置密码", "texts": texts[:2], "top_n": 2},
        timeout=600.0,
    )
    assert warmup.status_code == 200, warmup.text[:300]
    runs_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        r = client.post(
            f"{svc}/rerank",
            json={"query": "重置登录密码的步骤是什么？", "texts": texts, "top_n": 5},
            timeout=600.0,
        )
        assert r.status_code == 200, r.text[:300]
        runs_ms.append((time.perf_counter() - t0) * 1000)
    runs_ms.sort()
    print(
        f"rerank 50 texts   : p50={runs_ms[1]:.0f} ms  p95={runs_ms[-1]:.0f} ms "
        f"(3 runs, warm, CPU container)"
    )
    assert runs_ms[1] < 600_000, "50-text rerank took >10min — CPU baseline unusable"
