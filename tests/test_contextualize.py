"""Unit tests for the doc-title picker (contextualize.pick_title).

Pure logic: no docker, no DB, no model service — runs anywhere pytest runs.

Pins the agreed rule (2026-12-10 discussion): the first heading is the doc
title ONLY IF no heading at the same or a shallower level appears after it;
otherwise fall back to the provided fallback (usually path.stem). Rationale:
a title is unique at its level; a repeated level marks section headings, and
a later shallower heading proves the first heading was a section of a real
title that appears later.
"""

import httpx
import pytest

from services.common.chunking import Block, Chunk
from services.ingest.contextualize import (
    compose_final_text,
    flag_risky,
    make_chunk_prefixes,
    pick_title,
)


def h(level: int | None, text: str) -> Block:
    return Block(type="heading", text=text, level=level)


def p(text: str) -> Block:
    return Block(type="para", text=text)


def test_h1_title_with_h2_sections_is_picked():
    blocks = [h(1, "差旅报销制度"), h(2, "背景"), p("正文"), h(2, "报销流程")]
    assert pick_title(blocks, "fallback.md") == "差旅报销制度"


def test_section_first_with_same_level_later_falls_back():
    blocks = [h(2, "背景"), p("正文"), h(2, "方法"), h(2, "结论")]
    assert pick_title(blocks, "fallback.md") == "fallback.md"


def test_shallower_heading_later_falls_back():
    # Real title appears AFTER the first section heading.
    blocks = [h(2, "背景"), p("正文"), h(1, "差旅报销制度"), h(2, "报销流程")]
    assert pick_title(blocks, "fallback.md") == "fallback.md"


def test_single_heading_is_picked():
    blocks = [h(2, "背景"), p("正文")]
    assert pick_title(blocks, "fallback.md") == "背景"


def test_no_headings_falls_back():
    blocks = [p("一段"), p("二段")]
    assert pick_title(blocks, "fallback.md") == "fallback.md"


def test_empty_blocks_fall_back():
    assert pick_title([], "fallback.md") == "fallback.md"


def test_same_level_appendix_falls_back():
    # Accepted false negative (2026-12-10 discussion): a same-level heading
    # later in the doc demotes the first heading even when it was the title.
    blocks = [h(1, "差旅报销制度"), h(2, "背景"), h(1, "附录A")]
    assert pick_title(blocks, "fallback.md") == "fallback.md"


def test_title_after_cover_paragraph_is_still_picked():
    # Position-independent: a cover-page paragraph before the title changes
    # nothing (this is why the rule beats a "first few blocks" heuristic).
    blocks = [p("机密文件 仅限内部"), h(1, "差旅报销制度"), h(2, "背景")]
    assert pick_title(blocks, "fallback.md") == "差旅报销制度"


def test_heading_without_level_defaults_to_level_1():
    blocks = [h(None, "无层级标题"), h(2, "背景")]
    assert pick_title(blocks, "fallback.md") == "无层级标题"


# --------------------------------------------------------------------------- #
# Tier-2 chunk-level context prefix (design §3.3 ②): heuristics, generation,
# composition. Pure logic + faked OllamaClient — no docker, no model service.
# --------------------------------------------------------------------------- #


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


def test_chunk_prefix_unterminated_think_degrades(monkeypatch):
    # Regression pin for the _clean guard: an unterminated think block must
    # yield "" (nothing usable), never leak reasoning text into the index.
    _install_fake(monkeypatch, reply="<think>没有闭合的推理")
    prefixes = make_chunk_prefixes([_chunk("短表", kind="table")], doc_title="t", doc_excerpt="d")
    assert prefixes == [""]


def test_chunk_prefix_null_content_degrades(monkeypatch):
    # Proxy/non-Ollama backends may answer content=null — must degrade, not
    # raise (R2 never-raises contract).
    _install_fake(monkeypatch, reply=None)
    prefixes = make_chunk_prefixes([_chunk("短表", kind="table")], doc_title="t", doc_excerpt="d")
    assert prefixes == [""]


def test_doc_prefix_null_content_degrades(monkeypatch):
    # Same never-raises hole in tier ① make_prefix, fixed alongside tier ②.
    from services.ingest.contextualize import make_prefix

    _install_fake(monkeypatch, reply=None)
    assert make_prefix("正文", doc_title="t") == ""
