"""rerank-svc live-service tests: /rerank on bge-reranker-v2-m3 only.

These tests dial the REAL service brought up by docker compose — no mocks.
rerank-svc must be built and running:
    cd docker && docker compose up -d --build rerank-svc

Discipline (tests/conftest.py): unreachable service FAILs by default and
downgrades to SKIP under --skip-infra.

Dial note: services.common.settings.RERANK_SVC_BASE defaults to the
container-network endpoint (http://rerank-svc:8001) for in-compose callers.
Tests run on the HOST, so they dial the published port 127.0.0.1:8003
(override with RERANK_SVC_TEST_BASE).

Latency baselines (CPU, no GPU) are printed by the latency test; run with
`make test ARGS="-s tests/test_rerank_svc.py"` to see them. First container
boot downloads weights from the HF mirror into the rerank-hf-cache volume;
afterwards boots are warm. Poll timeout: RERANK_SVC_WAIT_S (default 120,
raise it for a genuinely first boot, e.g. RERANK_SVC_WAIT_S=1800).
"""

import os
import time

import httpx
import pytest

RERANK_SVC_BASE = os.environ.get("RERANK_SVC_TEST_BASE", "http://127.0.0.1:8003")
WAIT_S = float(os.environ.get("RERANK_SVC_WAIT_S", "120"))
# trust_env=False: system proxy settings otherwise hijack localhost calls.
client = httpx.Client(trust_env=False, timeout=600.0)


@pytest.fixture(scope="module")
def svc(request):
    deadline = time.monotonic() + WAIT_S
    last = "never reached"
    while time.monotonic() < deadline:
        try:
            r = client.get(f"{RERANK_SVC_BASE}/healthz", timeout=5.0)
            body = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Only transport/JSON failures are retried; contract assertions
            # below must fail fast, outside this handler.
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0)
            continue
        last = f"healthz {r.status_code}: {body}"
        if r.status_code == 200 and body.get("ready"):
            assert body.get("service") == "rerank-svc", body
            return RERANK_SVC_BASE
        if body.get("load_error"):
            pytest.fail(f"rerank-svc failed to load: {body}", pytrace=False)
        time.sleep(2.0)
    message = f"rerank-svc not ready after {WAIT_S}s at {RERANK_SVC_BASE}: {last}"
    if request.config.getoption("--skip-infra"):
        pytest.skip(message)
    pytest.fail(message, pytrace=False)


def test_healthz_reports_rerank_only(svc):
    body = client.get(f"{svc}/healthz").json()
    assert body["status"] == "ok"
    assert body["service"] == "rerank-svc"
    assert body["model"] == "BAAI/bge-reranker-v2-m3"
    assert body["ready"] is True
    assert "load_error" in body


def test_rerank_svc_does_not_expose_embed(svc):
    r = client.post(f"{svc}/embed", json={"texts": ["a"]})
    assert r.status_code == 404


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


def test_latency_baseline_rerank_50_texts(svc):
    """Warm p50 latency of /rerank over 50 candidates (fallback input)."""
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
