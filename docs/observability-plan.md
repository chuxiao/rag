# 可观测性方案（Observability Plan）

> 版本 2026-12-10 ｜ 对应设计文档 §7.4 与 Plan D ｜ 状态：待批准后实施
> 原则：**埋点投入在 OpenTelemetry 标准上，后端可插拔**——与 ChatClient 抽象同一哲学。

---

## 1. 总体形态

```
 services (ingest / rag-api / embed-svc / rerank-svc / admin)
   ├─ structlog JSON 日志（stdout，含 trace_id 关联）──→ docker logs（dev）/ Loki（生产）
   ├─ prometheus-client /metrics 端点 ──────────────→ Prometheus ──→ Grafana 看板 + Alertmanager
   └─ OpenTelemetry SDK（OTLP 导出）─────────────────→ Arize Phoenix（自托管单容器）
                                                        （规模上来后可换 Langfuse/Tempo，埋点代码不动）
```

**选型理由**：
- **OTel 优先**：埋点代码是一次性投入，span/metric 语义遵循 OpenInference 约定（LLM 应用事实标准），后端 Phoenix/Langfuse/Tempo 均可对接——私有化环境不锁死任何厂商
- **Phoenix 起步**：单容器 + 复用现有 Postgres，对 32GB 开发机负担最小；Langfuse 3.x 需要额外 ClickHouse+队列+对象存储，等评估回流需求真实出现再引入
- **Prometheus/Grafana**：指标与告警的私有化事实标准；业务计数器比日志检索更适合告警

## 2. 追踪（Traces）：一次请求一棵树

### 2.1 span 划分（对应现有代码）

```
/query 请求 (http span, 自动)
└─ rag.query                          ← app.py 查询处理根 span
   ├─ rag.retrieval                   ← retrieval.retrieve()
   │  ├─ rag.embed_query              ← _embed_query（embed-svc 调用）
   │  ├─ rag.hybrid_search            ← _hybrid_search（含两路子请求）
   │  └─ rag.rerank                   ← _rerank（超时降级在此可见）
   ├─ rag.generation                  ← generation.generate()
   │  ├─ llm.chat                     ← ChatClient 调用（重试可见为两个 span）
   │  └─ rag.citation_guard           ← 引用解析与校验
   └─ rag.query [属性见下]
```

灌库（`make ingest` / writer）一棵：

```
ingest.batch
└─ ingest.document                    ← 每 doc 一个
   ├─ ingest.parse                    ← 格式路由 + 解析（attr: format, blocks, low_confidence 计数）
   ├─ ingest.chunk                    ← chunk 数
   ├─ ingest.contextualize            ← Ollama 前缀调用（attr: prefix_len，空串=降级）
   ├─ ingest.embed                    ← 批次 attr: n_chunks
   ├─ ingest.pg_write                 ← 事务
   ├─ ingest.minio_write              ← 证据对象
   └─ ingest.milvus_write             ← per-target（失败=pending_reindex 可见）
```

admin（delete/reconcile）：`admin.delete_document` / `admin.reconcile`（attr: class1_purged, class2_synced, rescued, per-target 结果）。

### 2.2 span 属性（结构化字段先行，内容类脱敏）

| span | 属性 | 保护级别 |
|---|---|---|
| rag.query | user_groups_count、top_k、degraded、answer_len、citation_count、insufficient（信息不足与否） | 全量记录 |
| rag.hybrid_search | recall_dense、recall_sparse、fused_count、acl_groups_count、**filter_template_used（恒 true，防绕过的审计锚）** | 全量记录 |
| rag.rerank | candidates、latency_ms、degraded、timeout_s 配置值 | 全量记录 |
| llm.chat | model、prompt_tokens、completion_tokens、duration、retry_index | 全量记录 |
| rag.query / llm.chat 的**内容** | question 文本、answer 文本、chunk 文本摘要 | **dev 全量；生产改为：≤200 字符截断 + 用户组标签计数替代组名 + 开关 env `OTEL_RECORD_CONTENT`（默认 false）** |
| ingest.document | format、content_hash（前 12 位）、doc_id、chunk_count、duration_per_stage | 全量记录 |
| admin.reconcile | class1_purged、class2_synced、rescued、targets_ok/failed | 全量记录 |

依据书 7.10.5：结构化字段（耗时/计数/状态）足以回答运营问题；内容按诊断用途脱敏后入分析库。dev 阶段（单操作员）全量记录便于排障，生产切 env。

### 2.3 关联

- trace_id 写入响应头 `X-Trace-Id` 返回给调用方 + 写入同请求的所有日志行——排障时"从一条报错日志一键跳到完整调用树"
- 灌库批次 id 贯穿 ingest.document 各 span；reconcile 每轮一个 trace

## 3. 指标（Metrics）：RED 清单

### 3.1 查询侧（rag-api）

| 指标 | 类型 | 用途 / 告警阈值 |
|---|---|---|
| `rag_query_total`（含 outcome=ok/insufficient/fail_closed/degraded） | Counter | QPS；**fail_closed 次数突增 → 权限配置异常告警** |
| `rag_query_duration_seconds`（检索/重排/生成三段独立 Histogram） | Histogram | 端到端 P95 > 5s 或检索段 > 500ms 告警 |
| `rag_rerank_degraded_total` / `rag_rerank_total` | Counter | **降级率 > 50% 持续 15min → 性能退化告警（R10）** |
| `rag_citation_guard_violation_total` | Counter | 守卫重试率上升 → 模型引用纪律漂移（R5 相邻） |
| `rag_insufficient_answer_total` | Counter | 突增 → 语料覆盖缺口信号 |
| `rag_retrieval_recall_proxy`（fused 数/候选数） | Gauge | 融合候选过浅预警（R7 相邻） |

### 3.2 灌库侧（ingest）

| 指标 | 用途 / 告警 |
|---|---|
| `ingest_docs_total`（result=created/skipped/failed/pending_reindex） | 吞吐与失败率；pending_reindex > 0 持续 → 索引滞后告警 |
| `ingest_stage_duration_seconds`（parse/chunk/prefix/chunk_prefix/embed/pg/minio/milvus 分阶段） | 积压归因 |
| `ingest_low_confidence_chunks_total` | 占比突增 → 解析质量退化（R1） |
| `ingest_evidence_failures_total` | **> 0 持续 → 对象存储/时钟漂移排查**——evidence 上传失败被 R2 静默降级（仅 WARNING，evidence_refs 留空），不可观测即永久丢证据（2026-12-12 MinIO RequestTimeTooSkewed 实测） |
| `ingest_chunk_prefix_flagged_total` / `ingest_chunk_prefix_filled_total` | tier-② flagged/filled 比（设计 ~10%）；偏离即调启发式词表（§3.3 设计） |
| `ingest_queue_depth`（若引入队列） | **积压深度 > 阈值 → 新鲜度 SLA 告警（R9）** |

### 3.3 对账与新鲜度（admin）

| 指标 | 用途 / 告警 |
|---|---|
| `reconcile_orphans_purged_total` / `reconcile_expired_synced_total` / `reconcile_rescued_total` | **对账任务失败（job 未成功完成）→ P0 红线告警**；孤儿数突增 → 删除链路破损 |
| `index_freshness_seconds`（源变更→检索可见，需源系统事件配合） | 超 SLA 告警（R9） |

### 3.4 基础设施

Milvus 查询延迟与 CPU、PG 连接池占用、embed-svc / rerank-svc 容器内存、GPU 利用率（生产）：先用 compose 内 node-exporter/cAdvisor 级别的默认项，业务指标优先。

**部署 checklist——容器时钟同步（NTP）**：宿主与 Docker VM（及 VM 内 MinIO/Milvus）时钟偏差超 S3 签名容差时，evidence 上传会以 `RequestTimeTooSkewed` 被拒并走 R2 静默降级（2026-12-12 本机实测：macOS 宿主时钟阶跃 + Docker VM 未同步）。生产机器必须：宿主开 NTP、Docker Desktop/VM 开时间同步、告警对接 §5-A6。

## 4. 日志（Logs）

- **structlog JSON**：现有 logging 替换为结构化输出，键：`ts/level/logger/trace_id/span_id/event` + 业务字段；敏感字段（question/answer/chunk text）在 dev 记全、生产走 `LOG_RECORD_CONTENT=false` 同一开关
- 采集：dev 阶段 `make logs`（docker compose logs）够用；生产 Loki + Promtail（Grafana 系，与 Prometheus 同栈）
- 关键事件必须双写（日志 + 指标）：重排降级、fail-closed、引用守卫违规、pending_reindex 标记、对账救回（rescued）

## 5. 告警（Alertmanager，先做 6 条）

| # | 条件 | 级别 | 动作 |
|---|---|---|---|
| A1 | reconcile job 未在计划窗口成功 | **P0（红线 R4）** | 立即人工介入——对账是对账红线的最后防线，静默失效即反目标 |
| A2 | 孤儿清除数单轮 > 50 | P1 | 删除链路排查 |
| A3 | fail_closed 次数 > 基线 3σ | P1 | 权限映射/IAM 同步排查（R5） |
| A4 | rerank 降级率 > 50% 持续 15min | P2 | GPU 服务/负载排查（R10） |
| A5 | ingest pending_reindex > 0 持续 30min 或解析队列积压 > 阈值 | P2 | 新鲜度 SLA（R9） |
| A6 | `ingest_evidence_failures_total` 增速 > 0 持续 15min | P2 | 对象存储/容器时钟漂移排查（RequestTimeTooSkewed 族）——evidence 是审计与对账的证据链，静默丢失不可接受 |

通知渠道：私有化环境对接企业 IM webhook（飞书/钉钉/企业微信机器人），A1 另发邮件。

## 6. 实施步骤（增量，不打断现有链路）

| 阶段 | 工作量 | 交付 |
|---|---|---|
| **P1 日志与指标（半天）** | structlog 接入三服务；`/metrics` 端点 + §3 计数器（降级率/fail-closed/守卫违规/ingest 分阶段计数/evidence 失败计数/chunk 前缀 flagged-filled——现有模块级计数器升级为正式指标） | JSON 日志 + 可 curl 的指标端点 |
| **P2 追踪（1 天）** | compose 加 phoenix 单容器；OTel SDK（opentelemetry-sdk + instrumentation-fastapi/httpx）按 §2 埋 span；trace_id 进响应头与日志 | 一条 /query 的完整调用树可视 |
| **P3 看板与告警（半天）** | Prometheus + Grafana 容器；4 张看板（查询/灌库/对账/基础设施）；Alertmanager 5 条规则 | 告警可达 IM |
| **P4 生产化（随生产部署）** | Loki 日志集中；内容采集开关默认关；Langfuse 评估回流（Plan C 联动）；权限域维度打标 | 生产形态 |

**compose 增量合计**：phoenix + prometheus + grafana + alertmanager 四容器，内存增量 ~1.5GB（32GB 开发机余量充足）。

## 7. 与评估体系的关系（为什么这是 Plan C 的地基）

- trace 里的 rerank 降级 span、引用守卫违规 span、信息不足回答，就是生产回流评估题的直接素材（设计文档 §7.4"生产轨迹回流"）
- 指标定义（§3）与评估指标（设计文档 §7.1）一一对应：指标管"现在坏没坏"，评估集管"质量好不好"——同源不同粒度
- 落地 P2 后，Langfuse/Phoenix 里的 trace 可直接导出为评估输入，Plan C 不需要二次埋点
