"""embed-svc live-service tests: /embed MRL-512 on Qwen3-Embedding only.

These tests dial the REAL service brought up by docker compose — no mocks.
embed-svc must be built and running:
    cd docker && docker compose up -d --build embed-svc

Discipline (tests/conftest.py): unreachable service FAILs by default and
downgrades to SKIP under --skip-infra.

Dial note: services.common.settings.EMBED_SVC_BASE defaults to the
container-network endpoint (http://embed-svc:8001) for in-compose callers.
Tests run on the HOST, so they dial the published port 127.0.0.1:8001
(override with EMBED_SVC_TEST_BASE).

Latency baselines (CPU, no GPU) are printed by the latency test; run with
`make test ARGS="-s tests/test_embed_svc.py"` to see them. First container
boot downloads weights from the HF mirror into the embed-hf-cache volume;
afterwards boots are warm. Poll timeout: EMBED_SVC_WAIT_S (default 120,
raise it for a genuinely first boot, e.g. EMBED_SVC_WAIT_S=1800).
"""

import math
import os
import time

import httpx
import pytest

EMBED_SVC_BASE = os.environ.get("EMBED_SVC_TEST_BASE", "http://127.0.0.1:8001")
WAIT_S = float(os.environ.get("EMBED_SVC_WAIT_S", "120"))
EMBED_DIM = 512  # chunks_v1 dense FLOAT_VECTOR dim = MRL truncation target

# trust_env=False: this Mac has system-level proxy settings that httpx picks up
# for localhost calls (observed: connect refused -> 60s read hang); dial the
# published port directly.
client = httpx.Client(trust_env=False, timeout=120.0)


@pytest.fixture(scope="module")
def svc(request):
    deadline = time.monotonic() + WAIT_S
    last = "never reached"
    while time.monotonic() < deadline:
        try:
            r = client.get(f"{EMBED_SVC_BASE}/healthz", timeout=5.0)
            body = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Only transport/JSON failures are retried; contract assertions
            # below must fail fast, outside this handler.
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0)
            continue
        last = f"healthz {r.status_code}: {body}"
        if r.status_code == 200 and body.get("ready"):
            assert body.get("service") == "embed-svc", body
            return EMBED_SVC_BASE
        if body.get("load_error"):
            pytest.fail(f"embed-svc failed to load: {body}", pytrace=False)
        time.sleep(2.0)
    message = f"embed-svc not ready after {WAIT_S}s at {EMBED_SVC_BASE}: {last}"
    if request.config.getoption("--skip-infra"):
        pytest.skip(message)
    pytest.fail(message, pytrace=False)


def test_healthz_reports_embed_only(svc):
    body = client.get(f"{svc}/healthz").json()
    assert body["status"] == "ok"
    assert body["service"] == "embed-svc"
    assert body["model"] == "Qwen/Qwen3-Embedding-0.6B"
    assert body["ready"] is True
    assert "load_error" in body


def test_embed_svc_does_not_expose_rerank(svc):
    r = client.post(f"{svc}/rerank", json={"query": "q", "texts": ["a"]})
    assert r.status_code == 404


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


def test_latency_baseline_single_text_embed(svc):
    """Warm p50/p95 latency of a single-text /embed call (fallback input)."""
    _embed(svc, ["预热调用：让权重驻留内存并完成首次编译路径。"])  # warm-up, not timed
    runs_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        _embed(svc, ["企业知识库中权限过滤在检索层完成，重排只看有权的候选。"])
        runs_ms.append((time.perf_counter() - t0) * 1000)
    runs_ms.sort()
    print(
        "\n=== embed-svc CPU latency baselines ===\n"
        f"embed single text : p50={runs_ms[2]:.0f} ms  p95={runs_ms[-1]:.0f} ms "
        f"(5 runs, warm, CPU container)"
    )
    assert runs_ms[2] < 60_000, "single-text embed took >60s — CPU baseline unusable"
