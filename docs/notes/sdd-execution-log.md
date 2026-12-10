# SDD ledger — plan: /Users/yanzengyan/agents/rag/docs/plans/2026-12-09-core-rag-local.md

Branch: feature/core-rag-local ｜ Workspace: .superpowers/sdd/2026-12-09-core-rag-local/

## Preflight scan (2026-12-09)

| 任务对/任务 | 共享点 | 发现 | 裁定 |
|---|---|---|---|
| T1→全部 | compose/settings | model-svc 在 T1 中占位（T4 才有 Dockerfile） | 无冲突：T1 测试不含 model-svc 健康检查，计划一致 |
| T2→T9 | pg.py 接口 | T9 对账需要"全量 active 主键集"，T2 接口列表未定义 | Ruling: T9 实现时在 pg.py 增量加 `active_chunk_ids() -> set[str]`（接口扩展，不改已定接口）——代价：T9 实现者自行补充，风险低 |
| T3→T6 | collection ensure | T6 需对 MILVUS_TARGETS 多实例循环 ensure，T3 ensure 面向单 URI | Ruling: T3 的 `ensure_collection(uri)` 接受 uri 参数，默认值循环全部 targets——dispatch T6 时注明 |
| T4→T6/T7 | /embed /rerank 接口 | MODEL_SVC_BASE 已统一 | 无冲突 |
| T5→T6 | chunk_document | 接口签名一致 | 无冲突 |
| T6→T7/T8 | 样例数据依赖 | T7 测试依赖 T6 灌库 | 无冲突：计划明说 |
| T8→T9 | test_e2e_api.py 扩展 | T9 扩展 T8 的 e2e 文件 | 无冲突 |
| 全任务 | Global Constraints | 512 维/fail-closed/Ollama host/12-factor/TDD | 各任务步骤一致；无"断言空测试"类强制 |
| T8 | Ollama 依赖 | Ollama 未安装，brew 安装进行中（后台 bfv6ifm9a） | Ruling: T8 前确认 ollama serve 运行并 pull qwen3:8b；未完成则 T8 的 (a)(b) 走 skipif，补装后重跑 |

## Environment

- Docker 29.9.2 / Compose v5.6.1 ✅ ｜ arm64 / 32GB ✅
- git repo 初始化于 /Users/yanzengyan/agents/rag（误建在语雀目录的空 .git 已移至 /tmp/wrong-git-backup，无 commit 损失）
- Ollama 0.40.21 已装并启动（brew services），qwen3:8b 已拉取完成并验证

## Task log

（每任务完成追加：`Task N: complete (commits <base>..<head>, review clean/parked K)`）
- Task 1: dispatched (implementer running), BASE=bade256
- Task 1: DONE_WITH_CONCERNS (commit 7e48622). Concerns 均为环境适配观察，非正确性问题：①minio/minio 被网络策略拒 → bitnamilegacy/minio digest-pinned（compose 注释回换）②Milvus v2.6.0 锁定 ③2.6 需独立 etcd 容器（官方结构）④PG 映射 127.0.0.1:5433（宿主 5432 被占）
- Task 1: complete (commits bade256..7e48622, review approved, 7 Minor 记录在案)
  - Minor #7 为 Task 4 必带上下文：model-svc 占位块启用时需补容器侧 PG_DSN/MILVUS_URI/MINIO_ENDPOINT/REDIS_URL env（settings 默认值是宿主机侧）
  - Minor #2/#5/#6：minio 凭据测试硬编码、compose 凭据建议 ${VAR:-default} 插值、dial fixture 误报——留待后续任务顺手改进
- Task 2: dispatched (implementer running), BASE=7e48622
- Task 2: DONE (commit 13a3c8c, 7 passed). Ruling: acl_domain 空串由 Task 6 灌库层写默认域 'public'（Milvus 分区名兼容），权限过滤仍以 acl_labels 为主导——dispatch T6 时携带
- Task 2: fix round 1/5 dispatched (Important #1 版本混叠：insert_document_version 只开新版本不关旧版本/document_versions.expired_at 与旧 chunks.expired_at)
  - Ruling: 旧版本关闭在同事务内完成（UPDATE document_versions SET expired_at=new_eff WHERE doc_id AND expired_at IS NULL；同事务 UPDATE chunks SET expired_at 同窗口），不变量在数据层写路径维护，Task 6/3 无需补偿——并在测试钉住"v2 生效后 v1 不出现在 active"
  - Minors deferred: ①重复删除/未知doc 的 audit 不一致 ②insert_chunks 未校验 version_id 属于 doc_id ③时间窗口边界未测 ④documents 缺 source_uri 唯一约束 ⑤_AUDIT_ACTOR 硬编码
- Task 2: fix round 1 done (commits 13a3c8c..f24586d, 覆盖测试 3 passed/全量 7 passed, RED 实证)
- Task 2: complete (commits 7e48622..f24586d, fix round 1/5, re-review all addressed)
  - Re-review minors deferred: docstring 不变量措辞偏强；守卫分支（旧 chunk 已过期时切换）无测试且报告描述不准
  - Out-of-scope for final review: insert_document_version 对空 INSERT..SELECT 抛 TypeError（既有）；并发切换 MAX(version)+1 竞态由 UNIQUE 兜底（既有）
- Task 3: dispatched (implementer running), BASE=f24586d
  - Ruling: T3 仅做 ensure_collection(uri) 参数化单实例（MILVUS_URI）；MILVUS_TARGETS 多目标列表是 T6 writer 层职责（届时加 env），T3 不越界
  - Ruling: 中文 analyzer 配置以 pymilvus 2.6 实际 API 为准（jieba/chinese 类型均可），验收标准是 BM25 smoke test 通过
- Task 3: complete (commits f24586d..23a3c1d, review approved, R3 smoke 通过；7 Minor 记录在案)
  - ★ Ruling (T3 Minor #1, load-bearing)：expired_at nullable 行在 Milvus `now<expired_at` 过滤下默认被排除 → 检索层唯一查询入口必须用模板 `(status==1) && (effective_at<=T) && ((expired_at IS NULL) || (T<expired_at))`；Task 6 写 Milvus 保持现行版本 expired_at=NULL；T7 负责模板封装，T6/T7 dispatch 必带此裁定
  - 其余 minors deferred：ensure 早退不校验既有 schema；ensure 无 timeout 泄 channel；uri 参数化无自动化测试；_dial falsy 分支；干扰行 kind 标签；fixture scope
- Task 4: dispatched (implementer running), BASE=23a3c1d
  - 必带：Task 1 审查 Minor #7——model-svc 占位块启用时补容器侧 PG_DSN/MILVUS_URI/MINIO_ENDPOINT/REDIS_URL
- Task 4: complete (commits 23a3c1d..cae09ca, review approved, 5 Minor 记录在案)
  - 基线：embed 单条 p50≈229-267ms；rerank 50 条 p50≈5.7-6.0s（~115ms/对，CPU）→ T7 降级设计依据
  - ★ T7 dispatch 必带：审查 Minor #2——报告"p95"实为 max/小样本上界，T7 定超时阈值勿直接引用 p95 标签，按保守上界处理；Minor #5——model-svc top_n 缺省全量走最贵路径，T7 调用必须显式传 top_n
  - 其余 minors deferred：sticky load_error 不自愈+恢复流程未进仓库；请求规模无上限；报告行数误差
- Task 5: dispatched (implementer running), BASE=cae09ca
- Task 5: 实现者 6h 无落盘后催报——存活，自称完成只读分析、正在写测试，承诺本次 run 完成全步骤；再无产出即 TaskStop 重派 fresh
- Task 5: complete (commits cae09ca..43c8338, review approved, 5 Minor 记录在案)
  - minors deferred: <256 孤儿块未记 docstring；3 条防御路径无测试；注释误述不变量；死代码 or 1；报告 RED/GREEN 计数差 1
- Task 6: dispatched (implementer running), BASE=43c8338
- Task 6: complete (commits 43c8338..092ad5a, review approved)
  - ★ Ruling (plan-mandated Important #1)：services/common/ollama.py 计划排布失误（T6 Consumes 引用但 T8 才建）→ Task 7 创建该文件（ChatClient 协议 + OllamaClient，生产 vLLM 预留），并最小改动让 contextualize.py 复用——消除第二份直连实现
  - ★ Ruling (plan-mandated Important #2)：全套件 fixture 污染（TRUNCATE/drop_collection）转 T9 对账验证范围；测试 fixture 重构留 final review
  - minors deferred: PDF 样本字节不确定（--force 重建触发版本切换）；CLI 部分失败 exit 0（建议 --strict）；milvus_targets 不去重；low_confidence 无 warning 日志；同 uri 变内容 Milvus 旧行 NULL→新旧并存（T8 排期）；HTML 嵌套 table 丢外层；mark_pending_reindex 重复审计行；test_f 弱验证
- Task 7: dispatched (implementer running), BASE=092ad5a
- Task 7: DONE (commit 658a3ea, 10 passed)
  - Ruling: 开发机测量期 load 43.9 → rerank 1373-2390ms/对，默认(20候选+1.5s)常态降级=预期行为；RERANK_TIMEOUT_S/rerank_candidates 均为 env 可调，生产 GPU 预算内无需改默认；T8 e2e 若需测 rerank 生效路径显式调高 env
  - Interface: retrieve() 返回 RetrievalResult(chunks, degraded, timings)（T8 取 .chunks）；writer 增 expired_at 参数
- Task 7: fix round 1/5 dispatched (Important #1: rerank_candidates 预算可被 top_k>rc 绕过，docstring 与代码矛盾；修法=texts 取 fused[:rerank_candidates] + 补行为测试)
  - Minors deferred: ACL 转义仅字符串 pin 无行为测试（final review 候选）；httpx timeout 为 per-phase 非 deadline；降级计数非原子；RRF 平票抖动留观；OllamaClient options 可覆盖保留键；_get_client 无锁；timings 键不恒定（T8 用 .get()）
- Task 7: complete (commits 092ad5a..74ff6d6, fix round 1/5, re-review all addressed)
  - 契约钉：重排预算=fused[:rerank_candidates] 硬上限，成功路径返回至多 min(top_k, rc)，无 RRF 补位；降级/skip 路径不裁剪按 top_k
  - Re-review minors deferred: rerank-skip 分支 top_k 行为无专门测试；test_f 语料深度依赖
- Task 8: dispatched (implementer running), BASE=74ff6d6
- Task 8: complete (commits 74ff6d6..db5a4d0, review approved, 5 Minor 记录在案)
  - final review 候选：引用变体 [1,2] 静默漏检（含数字非纯整数括号组应计违规）；history role 未校验（Literal 闭口）；degraded 合并标志建议结构化 degraded_reasons；except Exception→503 留意勿掩 500
  - e2e 延迟：总 4.4-5.5s（rerank 恒降级 1.5s 超时 + 生成 2.2-3.6s）——贴 P95 5s 线，预算调优留收尾
- Task 9: dispatched (implementer running), BASE=db5a4d0
  - ★ Ruling (T6 Minor #5 排期落空修正)：对账职责扩展第二类清理——PG chunk 已 expired（expired_at<=now）但 Milvus 行 expired_at=NULL 的过期行，回写 expired_at（对齐事实源，消除新旧版本并存）；孤儿清理（第一类）照计划
- Task 9: DONE (commit d054317, 全量 81 passed, make smoke PASSED, make ingest BATCH=500 验证)
  - Ruling: ①pending_reindex 反向补齐（PG 有 Milvus 无）→ Plan B 排期 ③Redis 待对账队列→拉模式差集替代（YAGNI 认可）④active_chunk_ids set[int] 认可 ⑤scripts/smoke.py+make smoke 接受（计划验收 #2 的显式要求）
- Task 9: fix round 1/5 dispatched (Important #1: class-1 purge 竞态误删新行不可自愈+docstring 错误安全声明；修法=删除前新鲜 PG active 二次校验+快照后移+docstring 修正+操作纪律声明)
  - Minors deferred: class-1 delete 不分批（十万级 id 列表过大风险）；全集内存无规模边界文档；audit 后写（失败丢 trail）；死防御分支；重试末次 sleep；smoke 引私有 _minio_client+503 缺键裸 traceback；smoke 不覆盖 rerank 路径（超时记录进 baseline.md 候选）
- Task 9: complete (commits db5a4d0..39cbcbe, fix round 1/5, re-review all addressed)
  - Re-review out-of-scope minors: 守卫按 target 全量重读（Plan B 定点化）；运行时输出未回显并发纪律；rescued 只进日志不进 report schema
- ALL 9 TASKS COMPLETE — 进入 final review
- Final review: With fixes — 无 Critical；6 Important 合并前必修（①baseline.md 未提交+缺检索段 ②rerank_candidates 非 env 可调 ③[1,2] 引用守卫绕过 ④版本切换覆盖旧 MinIO 证据 ⑤ingest CLI 部分失败 exit 0 ⑥空 acl_labels 无行为 pin）；~30 deferred 裁定合理（测试隔离=生产化第一优先）；fix wave dispatched
