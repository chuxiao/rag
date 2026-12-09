# 核心 RAG 系统（本机 Docker）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 Apple Silicon 本机用 Docker 部署设计文档的核心链路：基础设施 → 灌库管道 → 混合检索+权限过滤 → Ollama 生成 → 软删除最小链路，样例语料端到端跑通，为十万级真实文档灌库就绪。

**Architecture:** 三存储分工（MinIO 原始证据 / PG 知识事实源 / Milvus 检索索引），Python 微服务三件（model-svc 嵌入+重排 / ingest-worker 灌库 / rag-api 检索+生成），单机部署形态（双活等 HA 手段留生产阶段）。解析器用 Docling（arm64 友好），接口抽象预留 MinerU 替换——这是对设计文档 3.1 的本机约束适配，GPU 服务器阶段切回。

**Tech Stack:** Python 3.12 + uv；Milvus 2.6 standalone（arm64 官方镜像）；PostgreSQL 16；MinIO；Redis 7；Docling；transformers（CPU）Qwen3-Embedding-0.6B（MRL 截断 512 维）+ bge-reranker-v2-m3；Ollama 宿主机（qwen3:8b，Metal 加速）。

**Spec:** `/Users/yanzengyan/agents/rag/docs/2026-12-09-enterprise-rag-design.md`（3.2/3.3/3.8/3.9/3.10/3.11 章节为直接依据）

## Global Constraints

- 本机为 Apple Silicon，Docker 容器**无 GPU/Metal**——所有模型容器按 CPU 跑；只有 Ollama 在宿主机可用 Metal
- 嵌入维度固定 **512**（MRL 截断，float32 存储；int8 量化是生产阶段 Milvus 索引参数，本机不开）
- 每条 Milvus 查询**必须**带 `status==1 AND effective_at<=now<expired_at` 过滤；权限标签过滤必须在**检索层下推**，任何绕过检索层的路径不允许存在（设计 G3/G6 红线）
- 所有服务配置从环境变量读取（12-factor），密钥不进 git
- 容器间通过 `host.docker.internal:11434` 访问宿主机 Ollama
- 测试框架 pytest；每任务先写失败测试再实现；提交信息 `feat:`/`test:`/`chore:` 前缀
- 项目根目录：`/Users/yanzengyan/agents/rag/`

## Review Focus

1. **中文 BM25 分词质量（R3）**：查询"退款政策"应命中含"退款"的中文 chunk，而不是仅英文词项——Task 3 的 analyzer smoke test 钉住
2. **权限标签为空的 chunk（R5）**：`acl_labels` 为空数组的 chunk 任何用户都不可见，而不是所有人可见（fail-closed）——Task 7 测试钉住
3. **已删除文档的查询可达性（R4）**：软删后的文档在 Milvus/检索结果中不可达——Task 9 e2e 钉住
4. **表格跨页/解析失败的输入（R1）**：解析低置信度时 chunk 带警告标记入库而不是静默丢弃或污染——Task 6 测试钉住
5. **生成引用与检索结果脱节**：回答中的引用 chunk id 必须存在于本次检索结果集，否则判失败——Task 8 测试钉住

## File Structure

```
rag/
├── docker/
│   ├── docker-compose.yml          # milvus/pg/minio/redis/model-svc + 卷与健康检查
│   ├── initdb/01-schema.sql        # PG 知识层建表
│   ├── model-svc.Dockerfile        # 嵌入+重排（CPU）
│   └── model-svc/                  # model-svc 源码（embed.py, rerank.py, app.py）
├── services/
│   ├── common/                     # settings.py, pg.py, milvus.py, ollama.py, chunking.py
│   ├── ingest/                     # parse.py, contextualize.py, embed_pipeline.py, writer.py, cli.py
│   ├── rag_api/                    # retrieval.py, generation.py, app.py
│   └── admin/                      # delete.py, reconcile.py（对账最小版）
├── data/samples/                   # 样例语料（md/html/含表格 pdf 各若干）
├── tests/                          # 与 services/ 对应的 pytest
├── pyproject.toml
└── Makefile                        # up/down/test/smoke/ingest 命令入口
```

---

### Task 1: 项目骨架与基础设施 compose

**Files:**
- Create: `docker/docker-compose.yml`、`Makefile`、`pyproject.toml`、`services/common/settings.py`
- Test: `tests/test_infra.py`

**Interfaces:**
- Produces: `settings` 对象（pydantic-settings）：`PG_DSN`、`MILVUS_URI`、`MINIO_ENDPOINT`、`REDIS_URL`、`OLLAMA_BASE=http://host.docker.internal:11434`、`MODEL_SVC_BASE=http://model-svc:8001`，所有组件共享

- [ ] **Step 1: 写失败测试** `tests/test_infra.py`：对每个组件断言健康检查可连（pg/milvus/minio/redis 用各自客户端 `list_databases`/`get_version`/`bucket_exists`/`ping`）

- [ ] **Step 2: 运行确认失败**（`make test`，组件未起，全部连接失败）

- [ ] **Step 3: 写 compose**：milvus-standalone（官方 `milvusdb/milvus:v2.6.x` standalone 模式，含内嵌 etcd/minio 依赖按官方 compose 结构）、postgres:16（挂载 `initdb/`）、minio、redis:7、model-svc（Task 4 提供 Dockerfile，此处先占位可注释）。全部带 healthcheck 与命名卷；`.env.example` 列出全部环境变量

- [ ] **Step 4: `make up && make test` 通过**

- [ ] **Step 5: Commit** `chore: infra compose + project skeleton`

### Task 2: PG 知识层 schema 与客户端

**Files:**
- Create: `docker/initdb/01-schema.sql`、`services/common/pg.py`
- Test: `tests/test_pg_schema.py`

**Interfaces:**
- Produces: `pg.py` 的 `insert_document()`, `insert_chunks(rows)`, `mark_deleted(doc_id)`（事务内置 status 变更+返回受影响 chunk id 列表）, `active_chunks_by_doc(doc_id, at_ts)`；表结构按设计 3.8：`documents / document_versions / chunks(text, acl_labels text[], acl_domain, effective_at, expired_at, status) / audit_log`

- [ ] **Step 1: 失败测试**：插入 document+chunks → 查询 active 集合；`mark_deleted` 后 chunks.status=0 且返回的 id 列表与 chunks 一致；`effective_at` 未来版本不出现在 active 查询
- [ ] **Step 2: 确认失败**
- [ ] **Step 3: 写 SQL 迁移 + `pg.py`**（psycopg pool，事务边界在函数内）
- [ ] **Step 4: 测试通过**
- [ ] **Step 5: Commit** `feat: pg knowledge layer schema + client`

### Task 3: Milvus collection 与中文 BM25 验证（R3）

**Files:**
- Create: `services/common/milvus.py`（schema 定义与 ensure 函数）
- Test: `tests/test_milvus_schema.py`

**Interfaces:**
- Produces: collection `chunks_v1`：`id INT64 pk` / `text VARCHAR(8192)`（analyzer=jieba）/ `dense FLOAT_VECTOR(512)` / `sparse SPARSE_FLOAT_VECTOR`（BM25 Function: text→sparse）/ `doc_id INT64` / `version_id INT64` / `acl_labels ARRAY<VARCHAR(64)>` / `acl_domain VARCHAR(64)`（Partition Key）/ `effective_at INT64` / `expired_at INT64` / `status INT8`；索引 dense HNSW(M=24, efConstruction=200) + sparse SPARSE_INVERTED_INDEX(bm25)

- [ ] **Step 1: 失败测试**：(a) ensure 后 collection 存在且 schema 字段齐全；(b) **中文 BM25 smoke**：插入两条中文 chunk（一条含"退款政策"，一条仅英文），查询 `sparse` 路"退款政策"，目标 chunk 排名第一
- [ ] **Step 2: 确认失败**
- [ ] **Step 3: 实现 schema 与 BM25 Function、jieba analyzer、HNSW 索引**
- [ ] **Step 4: 测试通过**——**若中文 BM25 排名失败（R3 触发），记录实测结果并在本任务内调整 analyzer 配置重试；连续失败则停下报告（设计预案：BM25 路换外挂 ES）**
- [ ] **Step 5: Commit** `feat: milvus collection + chinese bm25 verification`

### Task 4: model-svc（嵌入 MRL-512 + 重排，CPU）

**Files:**
- Create: `docker/model-svc.Dockerfile`、`docker/model-svc/{app.py,embed.py,rerank.py}`
- Test: `tests/test_model_svc.py`

**Interfaces:**
- Produces: `POST /embed {texts:[str]} -> {vectors:[[f32×512]]}`（transformers 加载 Qwen3-Embedding-0.6B，取末 token 隐层前 512 维，L2 归一化）；`POST /rerank {query:str, texts:[str], top_n:int} -> [{index, score}]`（CrossEncoder bge-reranker-v2-m3）
- Compose 中端口 8001

- [ ] **Step 1: 失败测试**：embed 返回 512 维且归一化（‖v‖≈1）；相同文本向量一致（确定性）；rerank 对明显相关文本给更高分
- [ ] **Step 2: 确认失败**
- [ ] **Step 3: 实现**（首次启动从 HF 镜像源下载权重进容器卷缓存）
- [ ] **Step 4: 测试通过；记录单条 embed 延迟与 50 条 rerank 延迟进测试输出**（本机 CPU 基线，供 Task 7 降级参数）
- [ ] **Step 5: Commit** `feat: model-svc embed(MRL512)+rerank`

### Task 5: 分块模块（结构感知 + 表格规则）

**Files:**
- Create: `services/common/chunking.py`
- Test: `tests/test_chunking.py`

**Interfaces:**
- Produces: `chunk_document(blocks: list[Block], meta: DocMeta) -> list[Chunk]`；`Block{type: heading|para|table|code, text, level}`，`Chunk{text: str, seq: int, heading_path: list[str], kind: str, low_confidence: bool}`；参数：目标 256–1024 token、重叠 10–20%、表格整块（type=table 永不拆分，附 heading_path）；解析置信度缺失的段落标 `low_confidence=True`（R1）

- [ ] **Step 1: 失败测试**：长段落按边界切且重叠；heading_path 正确继承；表格块整体保留且不被切碎；超 1024 token 的表格（畸形输入）标 low_confidence 而非丢弃
- [ ] **Step 2: 确认失败**
- [ ] **Step 3: 实现**（token 计数用嵌入 tokenizer 简化版：字符数/1.6 估算，避免容器内重复加载 tokenizer）
- [ ] **Step 4: 测试通过**
- [ ] **Step 5: Commit** `feat: structure-aware chunking`

### Task 6: ingest worker（解析→前缀→嵌入→双写）与灌库 CLI

**Files:**
- Create: `services/ingest/{parse.py,contextualize.py,writer.py,cli.py}`、`data/samples/`（≥10 份样例：md×4、html×3、含表格 pdf×3）
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: Task 2 `pg.py`、Task 3 collection、Task 4 `/embed`、Task 5 `chunk_document`、`services/common/ollama.py`（chat 接口，文档级摘要前缀：每文档一次调用，"只补出处/时间/主体/章节位置，不一致输出空字符串"，复用设计 3.3 纪律）
- Produces: `ingest_file(path) -> doc_id`；`make ingest BATCH=200`（可分批，为十万级真实文档就绪：按 doc 哈希幂等，重复灌同文档跳过）；**`parse.py` 第一层为格式路由**：md（直读标题结构）/txt（按段落）/html（DOM）/docx+pdf（Docling），统一输出 Block；未知扩展名拒绝入库并告警；MinIO 存原始文件+解析产物
- **生产迁移预留**：`writer.py` 的 Milvus 写入封装为 `MILVUS_TARGETS`（逗号分隔的实例 URI 列表）循环写入——本机 1 个实例，生产双活 = 2 个实例零代码改动

- [ ] **Step 1: 失败测试**：(a) md 样例灌库后 PG chunks 数>0 且 Milvus 可检索到其文本；(b) 重复灌库幂等（doc 数不变）；(c) 含表格 pdf 灌库后存在 kind=table 的 chunk 且 heading_path 非空；(d) Ollama 不可达时文档级前缀为空串但灌库成功（降级不阻塞，R2 纪律）；(e) txt 样例按段落产出 Block（heading_path 可为空）；(f) 未知扩展名（如 .bin）被拒绝且 PG/Milvus 均无残留
- [ ] **Step 2: 确认失败**
- [ ] **Step 3: 实现管道**（parse→chunk→contextualize→embed（batch 32）→ writer 事务写 PG 后写 Milvus（PG 为事实源，Milvus 失败则标记 doc status=pending_reindex 供对账））
- [ ] **Step 4: 测试通过；`make ingest` 全量样例跑通并打印耗时/成本统计**
- [ ] **Step 5: Commit** `feat: ingest pipeline + batch cli`

### Task 7: 检索核心（混合检索 + RRF + ACL 下推 + 重排降级）

**Files:**
- Create: `services/rag_api/retrieval.py`
- Test: `tests/test_retrieval.py`

**Interfaces:**
- Consumes: Task 3/4/6 的全部产出
- Produces: `retrieve(query: str, user_groups: list[str], top_k: int = 5, rerank_candidates: int = 20) -> list[RetrievedChunk{id, doc_id, text, score, acl_domain}]`；过滤表达式 `status==1 && effective_at<=ts && ts<expired_at && (array_contains_any(acl_labels, $groups))`，**groups 为空时返回空结果（fail-closed）**；RRF k=60；重排超时（env `RERANK_TIMEOUT_S=1.5`）降级为 RRF 序并打日志计数（R10）

- [ ] **Step 1: 失败测试**（用 Task 6 已灌样例）：(a) 中文查询召回相关 chunk 进 top-5；(b) **fail-closed**：user_groups=[] 返回空；(c) 仅组 A 权限的查询看不到仅组 B 的 chunk；(d) `expired_at<now` 的 chunk 不出现；(e) mock rerank 超时 → 结果仍返回（RRF 序）且降级计数器 +1
- [ ] **Step 2: 确认失败**
- [ ] **Step 3: 实现**（pymilvus hybrid_search 双路 + RRF；重排 httpx 带 timeout）
- [ ] **Step 4: 测试通过；记录 P50/P95 检索+重排延迟**
- [ ] **Step 5: Commit** `feat: hybrid retrieval + acl pushdown + rerank fallback`

### Task 8: 生成层与查询 API（Ollama + 引用）

**Files:**
- Create: `services/rag_api/{generation.py,app.py}`、`services/common/ollama.py`
- Test: `tests/test_generation.py`、`tests/test_e2e_api.py`

**Interfaces:**
- Produces: FastAPI `POST /query {question, user_groups} -> {answer, citations:[{chunk_id, doc_id}], degraded: bool}`；生成客户端实现为 `ChatClient` 协议（`chat(messages, options) -> str`），本机提供 `OllamaClient`（`qwen3:8b`，流式关闭、温度 0.2），**生产 vLLM（OpenAI 兼容）实现同一协议零改动接入**；系统提示强制"仅基于提供的材料回答；材料不足时输出'信息不足'"；引用校验：回答中引用的 chunk_id 必须在本次检索结果集内，否则该回答标记 `degraded=true` 并重试一次（Review Focus #5）

- [ ] **Step 1: 失败测试**：(a) e2e：样例文档灌库后 `/query` 返回带引用的答案且引用 id ∈ 检索结果；(b) 提问语料外问题 → 返回"信息不足"而非编造；(c) Ollama 不可达 → HTTP 503 且响应体含检索结果（检索直出降级，设计 4.4 L3 雏形）；(d) 引用 id 伪造场景 → degraded=true
- [ ] **Step 2: 确认失败**
- [ ] **Step 3: 实现**
- [ ] **Step 4: 测试通过（需宿主机 Ollama 已 pull qwen3:8b；CI/无 Ollama 环境跳过 (a)(b) 用 pytest.mark.skipif）**
- [ ] **Step 5: Commit** `feat: generation + query api + citation guard`

### Task 9: 软删除链路与最小对账（R4）

**Files:**
- Create: `services/admin/{delete.py,reconcile.py}`、`make reconcile` 入口
- Test: `tests/test_delete_reconcile.py`、扩展 `tests/test_e2e_api.py`

**Interfaces:**
- Consumes: Task 2 `mark_deleted`（返回 chunk id 列表）
- Produces: `delete_document(doc_id)`：PG 事务置 status → 逐条 Milvus delete（幂等重试）→ Redis 记录待对账条目；`reconcile()`：diff PG active 主键集 vs Milvus 主键集，孤儿向量删除并写 audit_log；MinIO 原始文件**保留**（查询不可达口径，设计 3.9）

- [ ] **Step 1: 失败测试**：(a) 删除后 `retrieve` 与 `/query` 均不可见该 doc 内容（e2e，R4）；(b) 手工制造 Milvus 孤儿（绕过 delete 直插），`reconcile` 后消失且 audit_log 有记录；(c) 重复删除幂等
- [ ] **Step 2: 确认失败**
- [ ] **Step 3: 实现**
- [ ] **Step 4: 测试通过**
- [ ] **Step 5: Commit** `feat: soft delete + reconciliation`

---

## 验收（本计划完成的定义）

1. `make up` 一条命令起全部基础设施；`make ingest` 灌入样例语料
2. `make smoke`：中文问题 → 带引用的回答 → 删除该文档 → 再查不可达
3. 全部 pytest 通过；检索+重排延迟与嵌入吞吐基线已记录（写入 `docs/notes/baseline.md`）
4. `make ingest BATCH=500` 干跑验证分批参数（真实十万级文档到位后直接可灌）

## 后续计划（本次不做）

- Plan B：同步管道双轨制（快/慢路径）、变更审核状态机、物理 compaction 编排、个信加速删除
- Plan C：评估框架（检索评估集跑批、RAGAS + LLM-as-a-Judge、报告）
- Plan D：越权/注入专项测试集、可观测性（OTel + Langfuse）、语义缓存、多轮对话（会话存储+指代改写，设计 3.11——本计划先跑通单轮）
