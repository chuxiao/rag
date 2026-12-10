# 拆分嵌入与重排服务实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `docker/model-svc` 的单进程服务拆成 `embed-svc` 与 `rerank-svc` 两个独立部署单元，保持 `/embed`、`/rerank` 契约与模型行为不变。

**Architecture:** 同一个镜像构建两个 FastAPI 入口；compose 启动两个容器，各自只加载一个模型、拥有独立 `/healthz`、端口、重启策略和权重卷。配置从单一 `MODEL_SVC_BASE` 切换为 `EMBED_SVC_BASE` / `RERANK_SVC_BASE`，灌库只依赖嵌入，问答同时依赖两者。

**Tech Stack:** Python 3.12、FastAPI、uvicorn、Docker Compose、pytest、httpx。

**Spec:** `docs/superpowers/specs/2026-12-10-split-embed-rerank-services-design.md`

## Global Constraints

- `/embed` 请求 `{texts, instruction}` → `{vectors}`，`/rerank` 请求 `{query, texts, top_n}` → `[{index, score}]`，结构与语义不得改变。
- 模型 ID 固定：`Qwen/Qwen3-Embedding-0.6B`、`BAAI/bge-reranker-v2-m3`。
- 两个服务容器内部端口都用 `8001`；宿主端口：embed `8001`，rerank `8003`。
- 配置名必须精确为 `EMBED_SVC_BASE`、`RERANK_SVC_BASE`；`MODEL_SVC_BASE` 必须从代码、测试、compose、Makefile、`.env.example`、README 中移除。
- 不新增 Python 依赖；继续使用现有 CPU 镜像。
- 不修改 PG/Milvus 数据模型、检索逻辑、排序分数语义。
- HTTP 调用继续使用 `trust_env=False`。
- **不要执行 `git commit` 或 `git push`**；用户未授权提交。每个任务以“报告改动与测试结果”结束，改动保留在工作区。
- 测试分两层：离线单测（无需基础设施）与 live 全栈测试（需要 `make up`）；`--skip-infra` 只允许 live 测试跳过。

## Review Focus

1. 停止 `rerank-svc` 后，`embed-svc` 的 `/healthz` 与 `/embed` 必须仍然正常；反之亦然。
2. `embed-svc` 必须对 `/rerank` 返回 404，`rerank-svc` 必须对 `/embed` 返回 404。
3. 每个 `/healthz` 只能报告自己的 `service` / `model` / `ready` / `load_error`。
4. 宿主机调用必须打 `127.0.0.1:8001`（embed）和 `127.0.0.1:8003`（rerank）；容器内调用必须打 `embed-svc:8001` / `rerank-svc:8001`。
5. 仓库运行时代码、测试、compose、Makefile、`.env.example`、README 中不能再出现 `MODEL_SVC_BASE` 或启动 `model-svc` 的指令。

---

## Task 1: 拆分服务并完成配置切换

**Files:**
- Create: `docker/model-svc/embed_app.py`
- Create: `docker/model-svc/rerank_app.py`
- Delete: `docker/model-svc/app.py`
- Modify: `docker/model-svc.Dockerfile`
- Modify: `docker/docker-compose.yml`
- Modify: `services/common/settings.py`
- Modify: `services/ingest/writer.py:161-180`
- Modify: `services/rag_api/retrieval.py:149-166`
- Modify: `services/ingest/cli.py:1-13`
- Modify: `Makefile:13-19,37-53`
- Modify: `.env.example:12-17`
- Create: `tests/test_service_split_config.py`
- Create: `tests/test_embed_svc.py`
- Create: `tests/test_rerank_svc.py`
- Delete: `tests/test_model_svc.py`
- Modify: `tests/test_ingest.py:35-102`
- Modify: `tests/test_retrieval.py:35-94`
- Modify: `tests/test_e2e_api.py:35-140`
- Modify: `tests/test_delete_reconcile.py:52-119`

**Interfaces:**
- Consumes: 现有 `embed.router`、`rerank.router`、`embed.EMBED_MODEL_ID`、`rerank.RERANK_MODEL_ID`、`embed.is_loaded()`、`embed.load_error()`、`rerank.is_loaded()`、`rerank.load_error()`。
- Produces:
  - `embed_app.app: FastAPI`，只挂 `/embed` 与 `/healthz`。
  - `rerank_app.app: FastAPI`，只挂 `/rerank` 与 `/healthz`。
  - `embed_app._warm() -> None`、`rerank_app._warm() -> None`，只预热本模型。
  - `settings.EMBED_SVC_BASE: str`、`settings.RERANK_SVC_BASE: str`。

- [ ] **Step 1: 写离线配置测试（先失败）**

Create `tests/test_service_split_config.py`:

```python
from services.common.settings import Settings, settings
from services.ingest import writer
from services.rag_api import retrieval


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, calls, payload):
        self.calls = calls
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None):
        self.calls.append((url, json))
        return _FakeResponse(self.payload)


def test_embed_texts_uses_embed_svc_base(monkeypatch):
    calls = []
    monkeypatch.setattr(settings, "EMBED_SVC_BASE", "http://embed-svc:8001")
    monkeypatch.setattr(
        writer.httpx,
        "Client",
        lambda **kwargs: _FakeClient(calls, {"vectors": [[0.0] * 512]}),
    )
    writer.embed_texts(["hello"])
    assert calls[0][0] == "http://embed-svc:8001/embed"


def test_rerank_uses_rerank_svc_base(monkeypatch):
    calls = []
    monkeypatch.setattr(settings, "RERANK_SVC_BASE", "http://rerank-svc:8001")
    monkeypatch.setattr(
        retrieval.httpx,
        "Client",
        lambda **kwargs: _FakeClient(calls, [{"index": 0, "score": 0.9}]),
    )
    ranked = retrieval._rerank("q", ["a"], timeout=1.0)
    assert calls[0][0] == "http://rerank-svc:8001/rerank"
    assert ranked == [(0, 0.9)]


def test_legacy_model_svc_base_is_gone():
    assert "MODEL_SVC_BASE" not in Settings.model_fields
    assert "EMBED_SVC_BASE" in Settings.model_fields
    assert "RERANK_SVC_BASE" in Settings.model_fields
```

- [ ] **Step 2: 写 live 服务测试（先失败）**

Create `tests/test_embed_svc.py`; move the four embed tests and `test_latency_baseline_single_text_embed` from `tests/test_model_svc.py`, renaming the fixture to `svc`. Use:

```python
import math
import os
import time

import httpx
import pytest

EMBED_SVC_BASE = os.environ.get("EMBED_SVC_TEST_BASE", "http://127.0.0.1:8001")
WAIT_S = float(os.environ.get("EMBED_SVC_WAIT_S", "120"))
EMBED_DIM = 512
client = httpx.Client(trust_env=False, timeout=120.0)


@pytest.fixture(scope="module")
def svc(request):
    deadline = time.monotonic() + WAIT_S
    last = "never reached"
    while time.monotonic() < deadline:
        try:
            r = client.get(f"{EMBED_SVC_BASE}/healthz", timeout=5.0)
            body = r.json()
            last = f"healthz {r.status_code}: {body}"
            if r.status_code == 200 and body.get("ready"):
                assert body.get("service") == "embed-svc", body
                return EMBED_SVC_BASE
            if body.get("load_error"):
                pytest.fail(f"embed-svc failed to load: {body}", pytrace=False)
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    message = f"embed-svc not ready after {WAIT_S}s at {EMBED_SVC_BASE}: {last}"
    if request.config.getoption("--skip-infra"):
        pytest.skip(message)
    pytest.fail(message, pytrace=False)


def test_healthz_reports_embed_only(svc):
    body = client.get(f"{svc}/healthz").json()
    assert body["service"] == "embed-svc"
    assert body["model"] == "Qwen/Qwen3-Embedding-0.6B"
    assert body["ready"] is True


def test_embed_svc_does_not_expose_rerank(svc):
    r = client.post(f"{svc}/rerank", json={"query": "q", "texts": ["a"]})
    assert r.status_code == 404
```

Keep `_embed`, `_norm`, existing embed tests, and the latency test unchanged except for `svc`.

Create `tests/test_rerank_svc.py`; move the two rerank tests and `test_latency_baseline_rerank_50_texts` from `tests/test_model_svc.py`, renaming the fixture to `svc`. Use:

```python
import os
import time

import httpx
import pytest

RERANK_SVC_BASE = os.environ.get("RERANK_SVC_TEST_BASE", "http://127.0.0.1:8003")
WAIT_S = float(os.environ.get("RERANK_SVC_WAIT_S", "120"))
client = httpx.Client(trust_env=False, timeout=600.0)


@pytest.fixture(scope="module")
def svc(request):
    deadline = time.monotonic() + WAIT_S
    last = "never reached"
    while time.monotonic() < deadline:
        try:
            r = client.get(f"{RERANK_SVC_BASE}/healthz", timeout=5.0)
            body = r.json()
            last = f"healthz {r.status_code}: {body}"
            if r.status_code == 200 and body.get("ready"):
                assert body.get("service") == "rerank-svc", body
                return RERANK_SVC_BASE
            if body.get("load_error"):
                pytest.fail(f"rerank-svc failed to load: {body}", pytrace=False)
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    message = f"rerank-svc not ready after {WAIT_S}s at {RERANK_SVC_BASE}: {last}"
    if request.config.getoption("--skip-infra"):
        pytest.skip(message)
    pytest.fail(message, pytrace=False)


def test_healthz_reports_rerank_only(svc):
    body = client.get(f"{svc}/healthz").json()
    assert body["service"] == "rerank-svc"
    assert body["model"] == "BAAI/bge-reranker-v2-m3"
    assert body["ready"] is True


def test_rerank_svc_does_not_expose_embed(svc):
    r = client.post(f"{svc}/embed", json={"texts": ["a"]})
    assert r.status_code == 404
```

Move the two rerank tests and the latency test unchanged except for `svc`.

Delete `tests/test_model_svc.py`.

- [ ] **Step 3: 更新四个全栈测试的 fixture**

Apply these replacements:

| File | Changes |
|---|---|
| `tests/test_ingest.py` | `MODEL_SVC_HOST` → `EMBED_SVC_HOST = os.environ.get("EMBED_SVC_TEST_BASE", "http://127.0.0.1:8001")`；fixture 只保存/设置 `settings.EMBED_SVC_BASE`；健康检查消息改成 `embed-svc`。 |
| `tests/test_retrieval.py` | 新增 `EMBED_SVC_HOST`、`RERANK_SVC_HOST`（默认 `8001` / `8003`）；fixture 保存/设置 `settings.EMBED_SVC_BASE` 和 `settings.RERANK_SVC_BASE`；`_wait_model_svc` 改成 `_wait_model_services`，两个 `/healthz` 都 `ready` 才返回；失败消息分别指出哪个服务未就绪。 |
| `tests/test_e2e_api.py` | 同上：两个 base、两个健康检查；失败消息分别指出服务名。 |
| `tests/test_delete_reconcile.py` | 同上：两个 base、两个健康检查；模块 fixture 保存/恢复两个字段。 |

- [ ] **Step 4: 运行新测试，确认按预期失败**

Run:

```bash
.venv/bin/python -m pytest tests/test_service_split_config.py tests/test_embed_svc.py tests/test_rerank_svc.py -v
```

Expected: FAIL/ERROR，原因是 `settings.EMBED_SVC_BASE` / `settings.RERANK_SVC_BASE` 不存在，或 `embed-svc` / `rerank-svc` 未启动。

- [ ] **Step 5: 新增两个 FastAPI 入口**

Create `docker/model-svc/embed_app.py`:

```python
"""embed-svc entrypoint: Qwen3-Embedding only."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

import embed


def _warm() -> None:
    try:
        embed.ensure_loaded()
    except Exception:  # surfaced via /healthz load_error; not fatal here
        pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warm, daemon=True, name="embed-warmup").start()
    yield


app = FastAPI(title="embed-svc", version="0.1.0", lifespan=lifespan)
app.include_router(embed.router)


@app.get("/healthz")
def healthz() -> dict:
    loaded = embed.is_loaded()
    return {
        "status": "ok",
        "service": "embed-svc",
        "ready": loaded,
        "model": embed.EMBED_MODEL_ID if loaded else None,
        "load_error": embed.load_error(),
    }
```

Create `docker/model-svc/rerank_app.py` with the same structure:

- module docstring `"""rerank-svc entrypoint: bge-reranker-v2-m3 only."""`
- `import rerank`
- `_warm()` calls `rerank.ensure_loaded()`
- `FastAPI(title="rerank-svc", ...)`
- `app.include_router(rerank.router)`
- `healthz()` returns `service="rerank-svc"`, `model=rerank.RERANK_MODEL_ID if loaded else None`, `load_error=rerank.load_error()`.

Delete `docker/model-svc/app.py`.

- [ ] **Step 6: 更新 Dockerfile**

Modify `docker/model-svc.Dockerfile`:

1. Header comment 改为“共享模型运行时镜像；两个入口：embed_app / rerank_app”。
2. `COPY` 改为：

```dockerfile
COPY docker/model-svc/embed.py docker/model-svc/rerank.py \
     docker/model-svc/embed_app.py docker/model-svc/rerank_app.py ./
```

3. `CMD` 改为：

```dockerfile
CMD ["uvicorn", "embed_app:app", "--host", "0.0.0.0", "--port", "8001"]
```

- [ ] **Step 7: 更新 settings 与两个调用方**

Modify `services/common/settings.py`:

- 顶层 docstring 把 `MODEL_SVC_BASE` 改为 `EMBED_SVC_BASE / RERANK_SVC_BASE`。
- 删除 `MODEL_SVC_BASE: str = "http://model-svc:8001"`。
- 新增：

```python
    EMBED_SVC_BASE: str = "http://embed-svc:8001"
    RERANK_SVC_BASE: str = "http://rerank-svc:8001"
```

Modify `services/ingest/writer.py`:

- `settings.MODEL_SVC_BASE + /embed` → `settings.EMBED_SVC_BASE + /embed`。
- 注释中的 `model-svc` 改为 `embed-svc`。

Modify `services/rag_api/retrieval.py`:

- `settings.MODEL_SVC_BASE + /rerank` → `settings.RERANK_SVC_BASE + /rerank`。
- `_rerank` docstring 中的 `model-svc` 改为 `rerank-svc`。
- `_embed_query` docstring 中的 `model-svc` 改为 `embed-svc`。

Modify `services/ingest/cli.py` 顶层 docstring：把 `MODEL_SVC_BASE` 改为 `EMBED_SVC_BASE`。

- [ ] **Step 8: 更新 compose**

Modify `docker/docker-compose.yml`:

1. 删除整个 `model-svc:` 服务块。
2. 新增 `embed-svc`：

```yaml
  embed-svc:
    build:
      context: ..
      dockerfile: docker/model-svc.Dockerfile
    environment:
      HF_ENDPOINT: ${HF_ENDPOINT:-https://hf-mirror.com}
    volumes:
      - embed-hf-cache:/models/hf
    ports:
      - "127.0.0.1:8001:8001"
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8001/healthz', timeout=5)"]
      interval: 15s
      timeout: 10s
      retries: 5
      start_period: 900s
    restart: unless-stopped
```

3. 新增 `rerank-svc`：

```yaml
  rerank-svc:
    build:
      context: ..
      dockerfile: docker/model-svc.Dockerfile
    command: ["uvicorn", "rerank_app:app", "--host", "0.0.0.0", "--port", "8001"]
    environment:
      HF_ENDPOINT: ${HF_ENDPOINT:-https://hf-mirror.com}
    volumes:
      - rerank-hf-cache:/models/hf
    ports:
      - "127.0.0.1:8003:8001"
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8001/healthz', timeout=5)"]
      interval: 15s
      timeout: 10s
      retries: 5
      start_period: 900s
    restart: unless-stopped
```

4. 顶层 volumes：删除 `model-hf-cache`，新增 `embed-hf-cache`、`rerank-hf-cache`。

- [ ] **Step 9: 更新 Makefile 与 .env.example**

Modify `Makefile`:

- 删除 `MODEL_SVC_HOST`，新增：

```make
EMBED_SVC_HOST ?= http://127.0.0.1:8001
RERANK_SVC_HOST ?= http://127.0.0.1:8003
```

- `ingest` 目标：

```make
	EMBED_SVC_BASE=$(EMBED_SVC_HOST) OLLAMA_BASE=$(OLLAMA_HOST) HF_ENDPOINT=$(HF_ENDPOINT) \
	$(PY) -m services.ingest.cli --batch $(BATCH) --paths $(PATHS)
```

- `api` 和 `smoke` 目标：

```make
	EMBED_SVC_BASE=$(EMBED_SVC_HOST) RERANK_SVC_BASE=$(RERANK_SVC_HOST) \
	OLLAMA_BASE=$(OLLAMA_HOST) $(PY) ...
```

- 注释里的 `MODEL_SVC_BASE` 改为两个新变量。

Modify `.env.example`:

- 删除 `MODEL_SVC_BASE=http://model-svc:8001`。
- 新增：

```dotenv
EMBED_SVC_BASE=http://embed-svc:8001
RERANK_SVC_BASE=http://rerank-svc:8001
```

- 更新相邻注释：宿主机侧分别覆盖为 `http://127.0.0.1:8001` 和 `http://127.0.0.1:8003`。
- 其余提到 `model-svc` 的注释改为对应服务名。

- [ ] **Step 10: 构建并启动两个服务**

Run:

```bash
cd docker && docker compose up -d --build --remove-orphans embed-svc rerank-svc
```

Expected: 两个容器启动；首次启动会从 HF 镜像下载各自权重（新卷），健康检查在 `start_period` 内通过。

- [ ] **Step 11: 运行离线与 live 拆分测试**

Run:

```bash
.venv/bin/python -m pytest tests/test_service_split_config.py -v
.venv/bin/python -m pytest tests/test_embed_svc.py tests/test_rerank_svc.py -v
```

Expected: 全部 PASS。`test_embed_svc.py` 打 `127.0.0.1:8001`，`test_rerank_svc.py` 打 `127.0.0.1:8003`。

- [ ] **Step 12: 跑受影响的全栈测试**

Run:

```bash
.venv/bin/python -m pytest tests/test_ingest.py tests/test_retrieval.py tests/test_e2e_api.py tests/test_delete_reconcile.py -v
```

Expected: PASS；Ollama 不可达时相关用例按现有 `requires_ollama` 规则 SKIP。

- [ ] **Step 13: 报告改动与结果（不要 commit）**

报告：修改文件列表、两个服务的健康检查输出、拆分测试与全栈测试结果、任何未通过项及原因。不要执行 `git commit` / `git push`。

---

## Task 2: 文档与残留引用清理

**Files:**
- Modify: `README.md`
- Modify: `docs/analysis/01-production-readiness.md`
- Maybe modify: `docs/observability-plan.md`（仅当出现 `model-svc` 旧服务名且描述当前形态）
- Verify: `services/`, `tests/`, `docker/`, `Makefile`, `.env.example`, `README.md`

**Interfaces:**
- Consumes: Task 1 完成的 `embed-svc` / `rerank-svc` 服务名、端口和配置名。
- Produces: 仓库文档与运行配置一致；无旧服务名残留。

- [ ] **Step 1: 更新 README 架构与部署说明**

Modify `README.md`:

1. 架构图中 `model-svc 嵌入+重排` 改为两个独立方框：`embed-svc 嵌入` 与 `rerank-svc 重排`。
2. 部署形态：compose 容器列表加入 `embed-svc` / `rerank-svc`，删除 `model-svc`。
3. 快速开始与常用命令：说明 `make up` 会启动两个模型服务；`make ingest` 只需要 embed；`make api` / `make smoke` 需要两个。
4. 配置表：`RERANK_CANDIDATES` / `RERANK_TIMEOUT_S` 保留；新增 `EMBED_SVC_BASE` / `RERANK_SVC_BASE`，删除 `MODEL_SVC_BASE`。
5. 目录结构：`docker/model-svc/` 说明改为“embed/rerank 两个入口 + 共享运行时镜像”。
6. 当前限制：把“model-svc CPU”相关描述改为两个服务。

- [ ] **Step 2: 更新评估文档的当前架构说明**

Modify `docs/analysis/01-production-readiness.md` 的 2.1 组件拓扑与 2.5 模型推理服务：

- 在文首或 2.1 加一句：`2026-12-10 更新：model-svc 已拆分为 embed-svc 与 rerank-svc 两个独立服务；下文其余生产差距结论不变。`
- 2.1 图中 `model-svc` 改为 `embed-svc` 与 `rerank-svc`。
- 2.5 表格中“嵌入/重排”两行对应的服务名更新。

- [ ] **Step 3: 全仓库搜索旧引用**

Run:

```bash
grep -rn "MODEL_SVC_BASE\|model-svc" \
  --include="*.py" --include="*.yml" --include="Makefile" \
  --include="*.md" --include=".env.example" .
```

Expected: 运行时代码、测试、compose、Makefile、`.env.example`、README 中零命中。历史复盘文档（`docs/rag-capacity-and-performance.md`）、设计文档、spec/plan 中允许保留旧名，但要在报告中列出。

- [ ] **Step 4: 跑离线测试**

Run:

```bash
.venv/bin/python -m pytest --skip-infra -q
```

Expected: PASS/SKIP，无 FAIL。

- [ ] **Step 5: 报告文档改动与搜索残留（不要 commit）**

报告：修改文件、grep 结果（含允许保留的历史文档）、离线测试结果。不要执行 `git commit` / `git push`。

---

## Task 3: 全栈验收与独立隔离验证

**Files:**
- No code changes expected. If a test fails, return to Task 1, fix, and rerun.

**Interfaces:**
- Consumes: Task 1 的两个服务与 Task 2 的文档一致性。
- Produces: 全栈验收记录；确认两个服务可独立停止/重启。

- [ ] **Step 1: 起全栈并等待健康**

Run:

```bash
make up
cd docker && docker compose ps
```

Expected: `embed-svc`、`rerank-svc` 均为 `healthy`；不得出现 `model-svc`。

- [ ] **Step 2: 验证端点与交叉 404**

Run:

```bash
curl -s http://127.0.0.1:8001/healthz
curl -s http://127.0.0.1:8003/healthz
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:8001/rerank \
  -H 'Content-Type: application/json' -d '{"query":"q","texts":["a"]}'
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:8003/embed \
  -H 'Content-Type: application/json' -d '{"texts":["a"]}'
```

Expected: 两个 healthz 都是 `ready: true` 且 `service` 分别为 `embed-svc` / `rerank-svc`；两个 cross 请求都是 `404`。

- [ ] **Step 3: 验证独立停止/重启**

Run:

```bash
cd docker
docker compose stop rerank-svc
curl -s http://127.0.0.1:8001/healthz
docker compose start rerank-svc
docker compose stop embed-svc
curl -s http://127.0.0.1:8003/healthz
docker compose start embed-svc
```

Expected: 停 rerank 时 embed 仍 `ready: true`；停 embed 时 rerank 仍 `ready: true`。

- [ ] **Step 4: 跑灌库、冒烟与全量测试**

Run:

```bash
make ingest
make smoke
.venv/bin/python -m pytest -q
```

Expected:
- `make ingest`：样例语料中 `malformed.bin` 按设计被拒，CLI exit 1 属预期；其余文件成功。
- `make smoke`：端到端通过（Ollama 可用时）。
- `pytest`：PASS/SKIP，无 FAIL。

- [ ] **Step 5: 报告验收结果（不要 commit）**

报告：compose 状态、两个 healthz、两个 cross 状态码、独立停止/重启结果、ingest/smoke/pytest 结果。不要执行 `git commit` / `git push`。

---

## Self-Review

**Spec coverage**

| Spec 要求 | 对应任务 |
|---|---|
| 两个独立进程/容器 | Task 1 Step 5–8 |
| 独立 `/healthz` | Task 1 Step 5、7；Task 2 Step 3 |
| 独立端口/重启/资源边界 | Task 1 Step 8；Task 3 Step 3 |
| `/embed`、`/rerank` 契约不变 | Task 1 Step 1、2、12 |
| 配置干净切换 | Task 1 Step 7、9 |
| Makefile/测试/文档同步 | Task 1 Step 3、9；Task 2 |
| 共享镜像、两个入口 | Task 1 Step 5、6 |
| 不换模型/不做 GPU/鉴权/指标 | Global Constraints |
| 验收标准 | Task 3 |

**Step scan**

- 每个测试步骤都给出文件名、可断言的行为或明确的搬运来源。
- 每个实现步骤给出精确文件、字段名、端口和 YAML/命令。
- 没有“TBD”“适当处理”“补测试”等空步骤。

**Type consistency**

- 配置名统一为 `EMBED_SVC_BASE` / `RERANK_SVC_BASE`。
- 服务名统一为 `embed-svc` / `rerank-svc`。
- 端口统一：容器 `8001`，宿主 embed `8001`，rerank `8003`。
- 健康检查字段统一：`status`、`service`、`ready`、`model`、`load_error`。

**Review Focus coverage**

- 独立停止/重启：Task 3 Step 3。
- 交叉 404：Task 1 Step 2、Task 3 Step 2。
- healthz 只报告自己：Task 1 Step 2、3。
- 宿主/容器地址：Task 1 Step 3、9、11。
- 旧引用清理：Task 2 Step 3。
