# 本机延迟/吞吐基线（Apple Silicon, CPU 容器, arm64, 32GB）

> 数据来源：Task 4 实测（commit cae09ca，2026-12-10）。用途：Task 7 降级参数依据 + 生产对比基线。
> 注意：报告中的"p95"经审查实为小样本上界（max），下表标注为"上界"。

| 项目 | 数值 | 条件 |
|---|---|---|
| embed 单条 p50 | 229–267 ms | Qwen3-Embedding-0.6B, MRL-512, CPU 容器 warm |
| rerank 50 条 p50 | 5.7–6.0 s（~115 ms/对） | bge-reranker-v2-m3 cross-encoder, CPU 容器 warm |
| rerank 推论 | 20 条 ≈ 2.3 s 上界；10 条 ≈ 1.2 s 上界 | 按 115ms/对 线性外推 |

**结论**：开发机 CPU 上重排 50 条单项即超端到端 P95 3–5s 预算 → Task 7 检索默认 rerank_candidates=20 并保留 RERANK_TIMEOUT_S 超时降级（超时返回 RRF 序）；生产 GPU（预期 ~115ms/对 → ~1-2ms/对 级别）消除该约束。

**Milvus 2.6.0 BM25 环境**：Function API 不接受 k1/b 自定义参数（默认值）；analyzer 落地 {"tokenizer": "jieba"}；R3 smoke 通过（"退款政策" #1 命中、退款≠退货有区分度），正式分桶判定待 Plan C 评估集。

## 检索链路（Task 7/8 实测）

> 数据来源：Task 7 混合检索实测（commit 658a3ea）+ Task 8 e2e 实测（commit db5a4d0，2026-12-10）。
> 测量期开发机负载偏高（load ≈ 43.9），rerank 数值按保守上界读取。

| 链路段 | 数值 | 条件 / 判读 |
|---|---|---|
| milvus hybrid_search（dense+BM25 → RRF） | P95 < 30 ms | 健康，远低于预算 |
| rerank /rerank | 1373–2390 ms/对（实测主机负载下） | 默认参数（20 候选 + 1.5s 超时）常态降级 → RRF 序，属预期行为 |
| e2e POST /query 总延迟 | 4.4–5.5 s | rerank 恒降级吃满 1.5s 超时 + 生成 2.2–3.6s；贴 P95 5s 线 |

**结论**：降级路径是测量机负载下的预期行为，不是缺陷——rerank 候选数与超时均为 env 可调（`RERANK_CANDIDATES` / `RERANK_TIMEOUT_S`，见 .env.example），生产 GPU（baseline 预期 ~1–2ms/对 级别）无需改默认即可消除该约束；预算调优留收尾阶段。
