# 拆分嵌入与重排服务设计（embed-svc / rerank-svc）

> 状态：待批准 ｜ 日期：2026-12-10 ｜ 代码基线：`main` @ `25da194`
> 范围：把当前 `docker/model-svc` 的单服务拆成两个独立部署单元，不改变模型、请求/响应契约和业务行为。

## 1. 意图与原因

当前 `docker/model-svc` 在一个进程里同时加载嵌入模型和重排模型，共用一套健康检查、资源限制和发布节奏。生产上这会带来四个问题：

1. 两个模型健康检查耦合，一个加载失败两个都不可用。
2. 一个模型 OOM/崩溃会带走另一个。
3. 嵌入和重排的负载曲线不同，无法独立扩缩容。
4. 换一个模型必须重启另一个，发布无法独立。

本次拆分只解决部署形态，不解决 GPU 化、动态批、鉴权、指标等生产化问题。

## 2. 目标与非目标

### 目标

1. `embed-svc` 和 `rerank-svc` 是两个独立进程/容器，各自只加载一个模型。
2. 每个服务有独立 `/healthz`、独立端口、独立重启和独立资源边界。
3. `/embed`、`/rerank` 的请求/响应结构与现在完全一致，调用方只改地址配置。
4. 现有测试、Makefile、冒烟脚本和文档同步更新，仓库内不再引用 `MODEL_SVC_BASE` 和 `model-svc`。
5. 共享同一个镜像构建，避免双镜像的重复维护；两个服务用不同入口启动。

### 非目标

1. 不换模型，不改 512 维 MRL、归一化、排序或引用逻辑。
2. 不引入 TEI/vLLM/SGLang，不做 GPU、动态批、并发上限。
3. 不增加鉴权、TLS、指标、追踪、资源 limits。
4. 不做旧 `MODEL_SVC_BASE` 的兼容 fallback（当前是测试环境，选择干净切换）。
5. 不改数据模型、PG/Milvus 写入、删除/对账逻辑。

### 反目标

1. 拆完后两个服务仍然共享同一个进程或同一个健康检查。
2. 只改 compose 不改配置，导致宿主机测试仍打旧地址。
3. 为了拆分重写模型代码或改变向量契约。

## 3. 约束

1. 现有 HTTP 契约不能变：`POST /embed {texts, instruction}` → `{vectors}`；`POST /rerank {query, texts, top_n}` → `[{index, score}]`。
2. 模型 ID 固定：`Qwen/Qwen3-Embedding-0.6B`、`BAAI/bge-reranker-v2-m3`。
3. 当前宿主端口：rag-api `8002`，旧 model-svc `8001`。新方案 embed 用 `8001`，rerank 用 `8003`。
4. 两个服务内部都用容器端口 `8001`，通过 compose 服务名区分：`embed-svc:8001`、`rerank-svc:8001`。
5. 继续使用现有 CPU 镜像和 `model-svc.Dockerfile`，不新增依赖。

## 4. 方案选择

| 方案 | 做法 | 取舍 | 结论 |
|---|---|---|---|
| **A（选定）** | 同一镜像、两个 FastAPI 入口、两个 compose 服务 | 达成独立进程/健康/扩缩容；构建维护成本最低 | 采用 |
| B | 两个独立 Dockerfile/镜像 | 隔离更彻底，但当前依赖完全相同，构建与维护翻倍 | 暂不采用 |
| C | 同容器双进程 | 故障域和资源限制仍耦合，不是真正的拆分 | 否决 |

## 5. 设计

### 5.1 代码布局

```text
docker/model-svc/
├── embed.py          # 不变：模型、router、加载逻辑
├── rerank.py         # 不变：模型、router、加载逻辑
├── embed_app.py      # 新增：只挂 embed.router，只预热嵌入模型
├── rerank_app.py     # 新增：只挂 rerank.router，只预热重排模型
└── app.py            # 删除：不再提供合并服务
```

`embed_app.py` 与 `rerank_app.py` 各自包含：

1. `lifespan` 中启动一个后台预热线程，只调用本模型的 `ensure_loaded()`。
2. `FastAPI(title="embed-svc" / "rerank-svc")`，只 `include_router` 本模型的 router。
3. `GET /healthz` 只报告本模型：

```json
// embed-svc
{"status": "ok", "service": "embed-svc", "ready": true,
 "model": "Qwen/Qwen3-Embedding-0.6B", "load_error": null}

// rerank-svc
{"status": "ok", "service": "rerank-svc", "ready": true,
 "model": "BAAI/bge-reranker-v2-m3", "load_error": null}
```

### 5.2 配置

`services/common/settings.py`：

- 删除 `MODEL_SVC_BASE`。
- 新增：

```python
EMBED_SVC_BASE: str = "http://embed-svc:8001"
RERANK_SVC_BASE: str = "http://rerank-svc:8001"
```

调用方：

| 位置 | 原来 | 改为 |
|---|---|---|
| `services/ingest/writer.py:172` | `settings.MODEL_SVC_BASE + /embed` | `settings.EMBED_SVC_BASE + /embed` |
| `services/rag_api/retrieval.py:162` | `settings.MODEL_SVC_BASE + /rerank` | `settings.RERANK_SVC_BASE + /rerank` |
| `services/rag_api/retrieval.py:149-153` | 经由 `embed_texts` 使用旧地址 | 自动跟随 `EMBED_SVC_BASE`，无需改逻辑 |

`services/ingest/cli.py` 和 `settings.py` 的 docstring 同步更新，不再提 `MODEL_SVC_BASE`。

### 5.3 Compose

`docker/docker-compose.yml`：

1. 删除 `model-svc` 服务。
2. 新增 `embed-svc`：

```yaml
embed-svc:
  build: {context: .., dockerfile: docker/model-svc.Dockerfile}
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

3. 新增 `rerank-svc`，结构与 `embed-svc` 相同，差异：

```yaml
  command: ["uvicorn", "rerank_app:app", "--host", "0.0.0.0", "--port", "8001"]
  volumes:
    - rerank-hf-cache:/models/hf
  ports:
    - "127.0.0.1:8003:8001"
```

4. 新增卷：`embed-hf-cache`、`rerank-hf-cache`；删除 `model-hf-cache`。
5. `rag-api` 仍不在 compose 内（本次不改变）。

### 5.4 Dockerfile

`docker/model-svc.Dockerfile`：

- `COPY` 继续拷贝 `app.py` 之外的四个文件：`embed.py`、`rerank.py`、`embed_app.py`、`rerank_app.py`。
- 删除对 `app.py` 的 COPY。
- 默认 `CMD` 改为 `uvicorn embed_app:app --host 0.0.0.0 --port 8001`；`rerank-svc` 在 compose 中用 `command` 覆盖。
- 文件头注释改为“共享模型运行时镜像，两个入口”。

### 5.5 Makefile

- 新增 `EMBED_SVC_HOST ?= http://127.0.0.1:8001`、`RERANK_SVC_HOST ?= http://127.0.0.1:8003`。
- 删除 `MODEL_SVC_HOST`。
- `ingest` 目标传 `EMBED_SVC_BASE=$(EMBED_SVC_HOST)`（不需要 rerank）。
- `api` / `smoke` 目标同时传 `EMBED_SVC_BASE` 和 `RERANK_SVC_BASE`。
- 注释同步更新。

### 5.6 测试

1. `tests/test_model_svc.py` 拆成两个文件：
   - `tests/test_embed_svc.py`：`/embed`、健康检查、延迟基线。
   - `tests/test_rerank_svc.py`：`/rerank`、健康检查、延迟基线。
2. 两个文件分别使用：
   - `EMBED_SVC_TEST_BASE`，默认 `http://127.0.0.1:8001`
   - `RERANK_SVC_TEST_BASE`，默认 `http://127.0.0.1:8003`
3. 增加契约测试：`embed-svc` 不暴露 `/rerank`（404），`rerank-svc` 不暴露 `/embed`（404）；各自 `/healthz` 只报告自己的 `service`/`model`。
4. 更新四个全栈测试文件中的 fixture：
   - `test_ingest.py`：只设 `settings.EMBED_SVC_BASE`，只等 embed 就绪。
   - `test_retrieval.py`、`test_e2e_api.py`、`test_delete_reconcile.py`：设置两个 base，等待 embed 和 rerank 都就绪。
5. 测试注释中的 “model-svc” 改为对应的服务名。

### 5.7 文档

1. `README.md`：架构图、部署说明、常用命令、配置表、端口说明更新为两个服务。
2. `.env.example`：替换 `MODEL_SVC_BASE` 为 `EMBED_SVC_BASE` / `RERANK_SVC_BASE`，说明宿主/容器地址差异。
3. `docs/analysis/01-production-readiness.md` 中“当前架构”描述在实现后补一条更新说明；不作为本次代码验收项。

## 6. 迁移与发布

1. 当前只有测试环境，无数据迁移。
2. 部署时执行 `docker compose up -d --build --remove-orphans`，旧 `model-svc` 容器会被移除。
3. 配置属于 breaking change：所有宿主机脚本、CI、`.env` 必须从 `MODEL_SVC_BASE` 切到两个新变量。
4. 回滚：保留旧镜像 tag 与旧 compose 文件即可；本次不涉及数据格式变化。

## 7. 验收标准

1. `make up` 后 `embed-svc`、`rerank-svc` 均健康。
2. `curl 127.0.0.1:8001/embed` 正常；`curl 127.0.0.1:8003/rerank` 正常。
3. `curl 127.0.0.1:8001/rerank` 返回 404；`curl 127.0.0.1:8003/embed` 返回 404。
4. 停止 `rerank-svc` 不影响 `embed-svc` 的 `/healthz` 和 `/embed`；反之亦然。
5. `make ingest`、`make smoke`、`make test` 通过（基础设施可用时）。
6. 仓库内 `grep -R "MODEL_SVC_BASE\|model-svc"` 不再命中运行时代码、测试、compose、Makefile、README、`.env.example`（历史评估文档除外）。
7. `/embed`、`/rerank` 的向量维度、分数范围和响应字段与拆分前一致。

## 8. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 测试 fixture 漏改，仍打旧 8001 的 rerank | 全仓库 grep + 两个健康检查 fixture + 契约测试 |
| 端口冲突（rag-api 8002） | rerank 宿主端口固定 8003；内部都用 8001 |
| 旧 model-svc 容器残留 | `--remove-orphans`；验收时 `docker compose ps` 检查 |
| 两个服务共用镜像，发布仍可能一起重建 | compose 支持只重建单个服务；镜像 tag 不变时另一个不受影响 |
| HF 权重重复下载 | 两个卷独立，但各自只下载自己的模型；可接受 |
| 宿主机 CPU 上两个进程仍互相抢核 | 本次不解决；后续用资源 limits / GPU 化 / 线程 pin |

## 9. 明确不做

1. 不拆成两个 Dockerfile/镜像（方案 B）。
2. 不换 TEI/vLLM，不改模型或推理参数。
3. 不加鉴权、TLS、指标、资源 limits。
4. 不保留 `MODEL_SVC_BASE` 兼容层。
5. 不改 `app.py` 之外的行为契约。

## 10. 实施顺序

1. 新增两个入口文件，删除 `app.py`。
2. 改 settings 与两个调用方。
3. 改 Dockerfile、compose、Makefile、`.env.example`。
4. 更新测试 fixture 与 model-svc 测试拆分。
5. 更新 README。
6. 起栈、跑契约测试、跑 `make ingest` / `make smoke` / `make test`。
