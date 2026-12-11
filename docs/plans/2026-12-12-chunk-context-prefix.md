# Chunk-level Context Prefix (设计 §3.3 分层增强 ②) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现 3.3 分层增强的第②层——仅对启发式筛出的高风险 chunk（过短/含指代词/跨章节引用，预期 ~10%）逐块生成 LLM 背景前缀，拼在文档级前缀之后、正文之前。

**Architecture:** 纯逻辑启发式（`flag_risky`）+ 逐块 LLM 调用（`make_chunk_prefixes`，共享一个 client，首个传输异常即短路降级）+ `compose_final_text` 统一拼装。writer 管道在文档级前缀之后接线，PG/Milvus/嵌入输入三者仍写同一份最终文本（single source of truth 不变）。

**Tech Stack:** 现有 httpx→Ollama 链路（`services/common/ollama.py`），无新依赖；pytest 纯单元测试（test_contextualize.py 模式）。

**Spec:** `docs/2026-12-09-enterprise-rag-design.md` §3.3（128–133 行）：分层增强 ①+②；前缀纪律 R2：只补确定性背景不做推断、与原文不一致输出空串、降级不阻塞。

**Branch:** `feat/chunk-context-prefix`（计划第 0 步创建，全部提交在该分支上）

## Global Constraints

- R2 纪律：Ollama 不可达/超时/异常 → 该块前缀 `""`，**绝不阻塞灌库**（与 `make_prefix` 同款降级）。
- 前缀纪律：提示词只允许"出处/时间/主体/章节位置/指代对象"等确定性背景；明确要求"信息不足或与原文不一致 → 输出空字符串"。
- `think: false` 顶层 payload + `_clean`（剥 `<think>`、压成单行、`PREFIX_MAX_CHARS=100` 截断）沿用现有实现。
- Single source of truth：PG text == Milvus text == 嵌入输入，均为拼装后的最终文本；**无前缀 chunk 的最终文本必须与现状逐字节一致**（compose 空前缀 = 原文）。
- 超时 `PREFIX_TIMEOUT_S = 30.0`；短路规则：一次传输异常 → 本文档剩余 flagged 块全部 `""`（避免 Ollama 宕机时 N×30s 拖死单文档）。
- 阈值 pin 定为模块常量，可调但必须在测试中 pin 住：`SHORT_CHUNK_TOKENS = 64.0`（≈100 字，estimate_tokens 口径）。
- 建库人决策（brainstorm dive-in，用户可随时纠正）：启发式词表为保守精选（压 ~10% 目标、避免全文误报）；flagged 块前缀**叠加**在文档级前缀之后（②解决①覆盖不了的块内指代，不替代①）；不做按 text-hash 去重的调用缓存（YAGNI）。

## Review Focus

1. **Ollama 宕机时逐块重试拖死灌库**：合理预期是整个文档最多付一次超时，剩余块秒降级。→ Task 1 `test_transport_failure_short_circuits_and_degrades` pin：首块异常后其余 flagged 块不发请求。
2. **启发式误报把 ~10% 打爆**：合理预期是干净文本不被 flag（成本闸门第一道），误报块由 LLM 确定性纪律兜底输出空串。→ Task 1 `test_clean_long_paragraph_not_flagged` pin 词表保守性；运行期比例经 Task 2 的 `chunks_prefixed` 统计暴露。
3. **未闭合 `<think>` 泄漏进索引**：合理预期输出空串。→ Task 1 `test_chunk_prefix_clean_and_capped` pin（复用 `_clean`，行为对 chunk 前缀同样成立）。
4. **拼装改变了无前缀块的原文**：合理预期空前缀拼装是恒等变换——否则污染重灌幂等与 diff 排查。→ Task 1 `test_compose_no_prefix_is_identity` pin。
5. **已灌库文档不会获得 chunk 前缀**（content-hash 幂等门直接跳过）：这是设计内行为（前缀变更属重索引范畴，R8 同族），写入 writer docstring 说明，不做迁移。→ Task 2 在既有 `test_d`（死 Ollama 端点）上追加 `result.n_chunk_prefixed == 0` 断言。

---

### Task 0: 建分支

**Files:** 无代码变更。

- [ ] `git checkout -b feat/chunk-context-prefix`，确认 `git branch --show-current` 输出分支名。

### Task 1: contextualize.py — 启发式 + 逐块前缀 + 拼装（纯逻辑优先）

**Files:**
- Modify: `services/ingest/contextualize.py`
- Test: `tests/test_contextualize.py`

**Interfaces:**
- Consumes: `Chunk`（`services/common/chunking.py`，字段 text/seq/heading_path/kind）；`OllamaClient`（`services/common/ollama.py`，`chat(messages, *, options) -> str`，异常向上抛）；现有 `_clean`/`PREFIX_MAX_CHARS`/`PREFIX_TIMEOUT_S`。
- Produces（Task 2 按此接线）:
  - `flag_risky(chunk: Chunk) -> str | None` — 返回 `"short" | "anaphora" | "cross_ref"` 之一或 `None`。
  - `make_chunk_prefixes(chunks: Sequence[Chunk], *, doc_title: str = "", doc_excerpt: str = "", timeout: float = PREFIX_TIMEOUT_S) -> list[str]` — 与 chunks 等长对齐，未 flag/降级均为 `""`，永不抛异常。
  - `compose_final_text(doc_prefix: str, chunk_prefix: str, body: str) -> str` — 非空前缀依序换行拼接。
- 模块级新增常量：`SHORT_CHUNK_TOKENS = 64.0`、`_ANAPHORA_RE`、`_CROSS_REF_RE`、`_CHUNK_PROMPT`。

- [ ] **Step 1: 写失败测试**（追加到 `tests/test_contextualize.py`）

```python
import httpx
from services.common.chunking import Chunk
from services.ingest.contextualize import (
    compose_final_text,
    flag_risky,
    make_chunk_prefixes,
)


def _chunk(text: str, *, kind: str = "para") -> Chunk:
    return Chunk(text=text, seq=0, heading_path=["第一章 总则"], kind=kind)


def test_short_chunk_is_flagged():
    assert flag_risky(_chunk("| 费用 | 限额 |\n|---|---|\n| 交通 | 500 |")) == "short"


def test_anaphora_chunk_is_flagged():
    assert (
        flag_risky(_chunk("该公司上一年度收入增长百分之三，上述规定自发布之日起执行。" * 20))
        == "anaphora"
    )


def test_cross_ref_chunk_is_flagged():
    assert flag_risky(_chunk("报销标准参见第三章预算管理的规定。" + "其余条款以正式发文为准。" * 40)) == "cross_ref"


def test_clean_long_paragraph_not_flagged():
    text = "员工出差须提前三日提交申请，经部门负责人审批后报备人事部备案。" * 10
    assert flag_risky(_chunk(text)) is None


def test_compose_stacks_doc_then_chunk_prefix():
    assert compose_final_text("文档背景", "块背景", "正文") == "文档背景\n块背景\n正文"


def test_compose_doc_only_keeps_legacy_shape():
    assert compose_final_text("文档背景", "", "正文") == "文档背景\n正文"


def test_compose_no_prefix_is_identity():
    assert compose_final_text("", "", "正文") == "正文"


def _install_fake(monkeypatch, reply="《员工手册》第三章：此处指年假天数。", error=None):
    import services.ingest.contextualize as ctx

    calls: list[str] = []

    class Fake:
        def __init__(self, timeout=None):
            self.base_url = "fake"

        def chat(self, messages, *, options=None):
            calls.append(messages[0]["content"])
            if error is not None:
                raise error
            return reply

    monkeypatch.setattr(ctx, "OllamaClient", Fake)
    return calls


def test_only_flagged_chunks_call_the_model(monkeypatch):
    calls = _install_fake(monkeypatch)
    chunks = [_chunk("| 费用 | 限额 |\n|---|---|\n| 交通 | 500 |", kind="table"),
              _chunk("正常段落文本，无指代无引用。" * 100)]
    prefixes = make_chunk_prefixes(chunks, doc_title="员工手册", doc_excerpt="文档正文")
    assert prefixes[0] != "" and prefixes[1] == ""
    assert len(calls) == 1


def test_transport_failure_short_circuits_and_degrades(monkeypatch):
    calls = _install_fake(monkeypatch, error=httpx.ConnectError("boom"))
    chunks = [_chunk("短表", kind="table"), _chunk("该公司上述规定适用于全体员工。" * 50)]
    assert make_chunk_prefixes(chunks, doc_title="t", doc_excerpt="d") == ["", ""]
    assert len(calls) == 1  # 首个异常后剩余 flagged 块不再发请求


def test_chunk_prefix_clean_and_capped(monkeypatch):
    reply = "<think>推理过程</think>《员工手册》第三章年假规定，" + "补充背景" * 100
    _install_fake(monkeypatch, reply=reply)
    prefixes = make_chunk_prefixes([_chunk("短表", kind="table")], doc_title="员工手册", doc_excerpt="d")
    assert "<think>" not in prefixes[0] and len(prefixes[0]) <= 100
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_contextualize.py -v`（或项目惯用的 `pytest` 入口，下同）
Expected: FAIL — `ImportError: cannot import name 'flag_risky'`

- [ ] **Step 3: 实现**（`services/ingest/contextualize.py`）

- 常量与词表（保守精选，模块 docstring 注明"词表可扩，扩前先看 `chunks_prefixed` 运行期比例"）：

```python
SHORT_CHUNK_TOKENS = 64.0
_ANAPHORA_RE = re.compile(
    r"(该公司|该单位|该部门|该员工|该客户|该制度|该规定|该办法|该标准|该方案|该项目|该系统|"
    r"该文件|该报告|上述|前述|以上条款|以下条款|这意味着|据此|对此)"
)
_CROSS_REF_RE = re.compile(
    r"(参见|详见|另见|见第[一二三四五六七八九十百0-9０-９]{1,4}[章节条款部分]|"
    r"第[一二三四五六七八九十百0-9０-９]{1,4}[章节条款部分](的)?(规定|要求|所述|内容))"
)
_CHUNK_PROMPT = (
    "你是企业知识库的检索块背景标注器。请只依据给定的文档背景与块原文，为下面这个检索块补充"
    "确定性背景：出处（文档标题）、章节位置、时间、主体，以及块内指代词（如\"该公司/上述\"）"
    "指向的具体对象。\n"
    "要求：\n"
    "1. 不得推断、不得编造原文没有的任何信息；\n"
    "2. 只输出一段不超过 60 字的中文短语，该短语将拼接在块正文之前；\n"
    "3. 若信息不足或与原文不一致，输出空字符串。\n\n"
    "文档标题（可能只是章节名或文件名，与原文不符时忽略）：{title}\n"
    "章节路径：{heading_path}\n"
    "文档原文（节选）：\n{doc_excerpt}\n"
    "块原文：\n{chunk_text}"
)
```

- `flag_risky`：判定顺序 short → anaphora → cross_ref，命中即返回（一个标签够日志/统计用）：

```python
def flag_risky(chunk: Chunk) -> str | None:
    if estimate_tokens(chunk.text) < SHORT_CHUNK_TOKENS:
        return "short"
    if _ANAPHORA_RE.search(chunk.text):
        return "anaphora"
    if _CROSS_REF_RE.search(chunk.text):
        return "cross_ref"
    return None
```

（`from services.common.chunking import Block, Chunk, estimate_tokens`）

- `make_chunk_prefixes`：一次 `flags` 计算；共享单个 client；`dead` 标记实现短路；每个请求 `options={"think": False}`；结果过 `_clean`；结束打 info 日志（flagged/filled 计数）。
- `compose_final_text`：`parts = [p for p in (doc_prefix, chunk_prefix) if p]; return "\n".join([*parts, body])`。
- 模块 docstring 补一段：第②层定位（仅 ~10% flagged 块、叠加在文档级前缀后）、短路降级规则、词表调整入口。

- [ ] **Step 4: 跑测试确认全绿**

Run: `pytest tests/test_contextualize.py -v`
Expected: 原有 pick_title 测试 + 新增测试全部 PASS

- [ ] **Step 5: Commit**

```bash
git add services/ingest/contextualize.py tests/test_contextualize.py
git commit -m "feat(contextualize): tier-2 chunk-level context prefix (design 3.3 ②)"
```

### Task 2: writer/cli 接线 + 统计 + 文档

**Files:**
- Modify: `services/ingest/writer.py`（pipeline 第 3 步、`IngestResult`、`ingest_batch`、模块 docstring）
- Modify: `services/ingest/cli.py`（stage_order + summary 打印）
- Test: `tests/test_ingest.py`（扩展既有 `test_d`）

**Interfaces:**
- Consumes: Task 1 的 `compose_final_text` / `make_chunk_prefixes`（签名见上）。
- Produces: `IngestResult.n_chunk_prefixed: int = 0`（默认值字段，追加在 `targets_failed` 之后，不破坏现有位置构造）；`ingest_batch` 汇总键 `"chunks_prefixed"`；timing 新增 stage `"chunk_prefix"`。

- [ ] **Step 1: 扩展失败测试**（`tests/test_ingest.py` 的 `test_d_ollama_unreachable_prefix_empty_but_ingest_succeeds`，死 Ollama 端点场景下追加断言）

```python
    assert result.n_chunk_prefixed == 0, "dead Ollama must yield zero chunk prefixes"
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_ingest.py::test_d_ollama_unreachable_prefix_empty_but_ingest_succeeds -v`
Expected: FAIL — `IngestResult` 无 `n_chunk_prefixed` 属性

- [ ] **Step 3: 实现 writer 接线**

`ingest_file` 中（现 239–243 行区域）：

```python
doc_body = "\n\n".join(b.text for b in blocks)
title = pick_title(blocks, path.stem)
prefix = make_prefix(doc_body, doc_title=title)
_t = time.perf_counter()
chunk_prefixes = make_chunk_prefixes(chunks, doc_title=title, doc_excerpt=doc_body)
timings["chunk_prefix"] = time.perf_counter() - _t
final_texts = [compose_final_text(prefix, cp, c.text) for c, cp in zip(chunks, chunk_prefixes)]
n_prefixed = sum(1 for cp in chunk_prefixes if cp)
```

import 行改为 `from services.ingest.contextualize import compose_final_text, make_chunk_prefixes, make_prefix, pick_title`；`IngestResult` 返回值带上 `n_chunk_prefixed=n_prefixed`；`ingest_batch` 汇总加 `"chunks_prefixed": sum(r.n_chunk_prefixed for r in results)`；模块 docstring 第 3 步补：②层仅对 flagged 块生成、叠加在①后、已入库文档经 hash 门跳过不补前缀（设计内）。

- [ ] **Step 4: 实现 cli 报表**

`stage_order` 在 `"prefix"` 后插 `"chunk_prefix"`；totals 初始化与累计加 `chunks_prefixed`；summary 打印 `chunks prefixed : N`（紧跟 `chunks written` 行）。

- [ ] **Step 5: 跑测试确认通过**

Run: `pytest tests/test_ingest.py tests/test_contextualize.py -v`（docker 栈在位时全量跑；`make up` 未启动时 docker 用例按现有 fixture 行为 skip，此步骤须在栈启动状态下验证一次）
Expected: PASS（含扩展后的 test_d）

- [ ] **Step 6: 全量回归**

Run: `pytest --skip-infra -q`（无 docker 时）或 `pytest -q`（栈在位）
Expected: 全绿，无回归

- [ ] **Step 7: Commit**

```bash
git add services/ingest/writer.py services/ingest/cli.py tests/test_ingest.py
git commit -m "feat(ingest): wire tier-2 chunk prefixes into the pipeline with stats"
```

## 验收口径（对齐 spec）

- 干净语料下 flagged 比例可用 `make ingest` 的 `chunks prefixed / chunks written` 直接读出，对照设计 ~10% 预期；显著偏离则调词表/`SHORT_CHUNK_TOKENS`（改动落在 Task 1 常量，测试相应 pin）。
- 端到端收益验证（评估集配对）属设计 §3.3 的 R2 评估纪律，不在本计划范围——本地样例只验证管道正确性与降级安全。
