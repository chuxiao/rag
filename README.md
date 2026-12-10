# 企业级 RAG 系统（本机开发部署）

私有化部署的知识库问答系统：员工/客服用自然语言提问，系统从内部文档检索依据，由私有化大模型生成**带引用**的回答。

| 维度 | 数值 |
|---|---|
| 文档规模 | 十万级起步，架构直接支持百万级 |
| 增删能力 | 日变更 <1% 即时生效；删除"查询不可达" + 每日对账兜底 |
| 延迟 | 端到端 P95 < 5s（检索+重排段 < 500ms；本机 CPU 详见基线） |
| 并发 | 峰值 500 QPS（语义缓存 + 模型分流，生产阶段实现） |
| 红线 | 越权返回 = 失败；已删内容可查 = 失败 |
| 测试 | 106 passed（live 全栈，含端到端 e2e） |

## 架构

```
      ┌─────────────────────────────────────────────────┐
      │          用户 / 下游系统（Web/IM/工单）              │
      └────────────────────┬────────────────────────────┘
                           │ POST /query（问题 + 用户组）
           ┌───────────────▼───────────────┐
           │        rag-api (FastAPI)       │
           │ 改写→缓存→混合检索→权限过滤→重排   │
           │   →LLM 生成→引用校验             │
           └──┬──────────┬──────────┬──────────┬──┘
              │          │          │          │
    ┌─────────▼───┐ ┌───▼──────┐ ┌───▼───────┐ ┌──▼─────────┐
    │ Milvus 2.6   │ │ embed-svc │ │ rerank-svc │ │ LLM 服务    │
    │ 稠密HNSW+BM25 │ │ 嵌入      │ │ 重排       │ │ 本机Ollama  │
    │ (可重建)      │ │ (CPU容器) │ │ (CPU容器)  │ │ 生产vLLM    │
    └─────────┬───┘ └──────────┘ └───────────┘ └────────────┘
              │ 升级/故障 → 全量重建
    ┌─────────▼──────────────────────────────┐
    │    PostgreSQL 知识层 —— 唯一事实源          │
    │  文档版本｜chunk全文｜权限｜生效失效时间｜审计  │
    └─────────┬──────────────────────────────┘
              │ 知识源头
    ┌─────────▼──────────┐
    │ MinIO 证据层（原始文档）│
    └────────────────────┘
```

**核心设计**：三个存储是一条"重建链"——Milvus 索引可随时从 PG 全量重建，PG 知识从 MinIO 原始文档解析而来。因此换嵌入模型、切分布式、索引故障，都只需"重建"而非"迁移"。

**写路径**：源文档 → 格式路由（md/txt/html 直读，pdf/docx 走 Docling，未知格式拒绝）→ 结构感知分块（256–1024 token，表格整块）→ 文档级上下文前缀（解决指代丢失）→ 嵌入（Qwen3-Embedding，MRL 截断 512 维）→ 双写（PG 事务先行 → Milvus）。

**读路径**：指代改写 → 混合检索（稠密向量 + BM25，RRF k=60）→ **权限过滤在检索层下推（fail-closed）** → cross-encoder 重排（top-50→top-5，超时降级 RRF 序）→ LLM 生成（强制引用、材料不足明说）→ 引用校验。

**三条红线**（均有行为级测试钉住）：越权不可见（含空权限标签 fail-closed）；删除后 retrieve 与 /query 双路不可达；审计只记元数据不存内容。

## 部署方案

**当前形态：本机开发部署（Apple Silicon，Docker）**

```
1 台 Mac（Docker Desktop/OrbStack）
├─ 容器：milvus-standalone(+etcd/minio伴生) / postgres / minio / redis / embed-svc(CPU) / rerank-svc(CPU)
├─ 宿主机：Ollama（qwen3:8b，Metal 加速——容器拿不到 GPU，故生成层在宿主）
└─ 数据：Docker 命名卷（make down 保留；down -v 彻底清空）
```

**生产演进**（代码主干不动）：加一台 32GB 机器变双活双实例（`MILVUS_TARGETS` 多目标写入已实现）→ 模型服务（embed-svc / rerank-svc）换 GPU 镜像 → 补监控与语义缓存。百万级时内存仍单机可容（512 维 ~11GB/实例）。完整两档方案与触发条件见设计文档 §4/§5。

## 快速开始

前置：Apple Silicon Mac；Docker 运行中；Python 3.12（项目 venv 于 `.venv/`）；宿主机 [Ollama](https://ollama.com) 已装且 `ollama pull qwen3:8b`。

```bash
make up          # 1. 起基础设施 + embed-svc / rerank-svc 两个模型服务（等待健康检查通过）
make samples     # 2. (可选) 生成样例语料（md/txt/html/带表格PDF）
make ingest      # 3. 灌库（只需 embed-svc 健康；样例含 malformed.bin 按设计被拒 → CLI exit 1 属预期）
make api         # 4. 启动查询服务 (127.0.0.1:8002；依赖 embed-svc + rerank-svc)
make smoke       # 5. 端到端冒烟：灌→带引用回答→删除→双路不可达（需两个模型服务 + Ollama）
```

提问：

```bash
curl -X POST http://127.0.0.1:8002/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "年假有几天？", "user_groups": ["public"]}'
# → {"answer": "...[1]...", "citations": [{"chunk_id":..., "doc_id":...}], "degraded": false}
```

**灌自己的文档**：`make ingest BATCH=500 PATHS=/path/to/your/docs`——按内容哈希幂等（重灌同文件自动跳过），分批可断点续灌；十万级 PDF 为主时建议先看 `docs/notes/baseline.md` 的解析吞吐预估。

### 从旧版本升级（model-svc 拆分前）

旧栈只有一个 `model-svc` 容器并占用宿主 8001 端口。拆分后改为 `embed-svc` / `rerank-svc` 两个服务，需按以下步骤升级：

1. 从 `.env` 中删除旧的 `MODEL_SVC_BASE`（已废弃），改用 `EMBED_SVC_BASE` / `RERANK_SVC_BASE`。
2. 执行 `make up`。该目标带 `--remove-orphans`，会自动移除旧的 `model-svc` 容器，释放其占用的宿主端口，再启动新服务。

## 常用命令

| 命令 | 作用 |
|---|---|
| `make up` / `make down` / `make ps` / `make logs` | 栈生命周期（down 保留数据卷） |
| `make ingest BATCH=500 PATHS=...` | 灌库（幂等分批；诚实退出码：任何失败 exit 1） |
| `make api` | 启动查询服务（端口 8002） |
| `make smoke` | 端到端验收冒烟 |
| `make reconcile` | 每日对账（孤儿清除 + 过期行回写；建议 cron） |
| `make test ARGS="--skip-infra"` | 全量测试（106 个；`--skip-infra` 离线跑纯逻辑子集） |
| `make samples` | 重新生成样例语料 |

## 配置

全部经环境变量（复制 `.env.example` 为 `.env` 可覆盖，键与 `services/common/settings.py` 一一对应）。常用：

| 键 | 默认 | 说明 |
|---|---|---|
| `MILVUS_TARGETS` | 空（=单实例） | 逗号分隔多 URI，生产双活填 2 个 |
| `RERANK_CANDIDATES` / `RERANK_TIMEOUT_S` | 20 / 1.5 | 重排预算与超时（CPU 基线见基线文档；生产 GPU 可放宽） |
| `EMBED_SVC_BASE` / `RERANK_SVC_BASE` | `http://embed-svc:8001` / `http://rerank-svc:8001` | 嵌入/重排服务地址；宿主机侧分别用发布端口 8001 / 8003 |
| `OLLAMA_MODEL` | qwen3:8b | 生成模型 |
| `HF_ENDPOINT` | hf-mirror.com | 模型权重下载源（embed/rerank 权重各 ~2–2.5GB 入命名卷） |

注意：宿主机侧调用（ingest/pytest/api）时 `EMBED_SVC_BASE`/`RERANK_SVC_BASE`/`OLLAMA_BASE` 需用发布端口（Makefile 已处理）；容器侧默认走 compose 服务名。

## 目录结构

```
├── docker/            # compose、PG 建表 SQL、embed/rerank 两个入口 + 共享运行时镜像
├── services/
│   ├── common/        # settings / pg / milvus / chunking / ollama
│   ├── ingest/        # 格式路由解析 → 分块 → 前缀 → 嵌入 → 双写 + CLI
│   ├── rag_api/       # 混合检索 + 生成 + /query API
│   └── admin/         # 软删除 + 两类对账（孤儿清除/过期回写）
├── scripts/           # smoke 冒烟、样例生成
├── data/samples/      # 样例语料
├── tests/             # 106 tests（live 全栈 + 纯逻辑离线两层）
└── docs/              # 设计与执行文档（见下）
```

## 文档索引

| 文档 | 内容 |
|---|---|
| `docs/2026-12-09-enterprise-rag-design.md` | **详细设计决策记录**：全流程方案取舍、两档部署、风险清单 R1–R15、评估体系 |
| `docs/rag-design-guide.md` | **阅读版方案**：人类向叙述 + 全套架构图 + 术语表 |
| `docs/plans/2026-12-09-core-rag-local.md` | 实现计划（9 任务 TDD） |
| `docs/notes/baseline.md` | 延迟/吞吐基线（本机 CPU；生产对比用） |
| `docs/notes/sdd-execution-log.md` | 执行日志：全部裁定与审查结论 |

## 当前限制与路线

- **生产化第一优先**：测试套件与操作数据共用 PG 库/collection（`make test` 会清空已灌数据，`make ingest` 分钟级重建）——接真实语料前需做测试隔离
- **已声明的 Plan B**（同步管道双轨制完整版、pending_reindex 反向补齐、30 天物理清除、个信加速删除）：见设计文档 §9
- **Plan C**（评估框架：检索评估集、RAGAS + LLM-as-a-Judge）、**Plan D**（安全专项、可观测性、语义缓存、多轮对话）：见设计文档 §10 触发器
- 本机 CPU 上 embed-svc / rerank-svc 均为 CPU 容器、无 GPU：嵌入与重排延迟受限，重排常态超时降级（RRF 序兜底），生产换 GPU 镜像后消除——调参见 `RERANK_CANDIDATES`/`RERANK_TIMEOUT_S`
