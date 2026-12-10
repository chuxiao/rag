"""Unit tests for the doc-title picker (contextualize.pick_title).

Pure logic: no docker, no DB, no model service — runs anywhere pytest runs.

Pins the agreed rule (2026-12-10 discussion): the first heading is the doc
title ONLY IF no heading at the same or a shallower level appears after it;
otherwise fall back to the provided fallback (usually path.stem). Rationale:
a title is unique at its level; a repeated level marks section headings, and
a later shallower heading proves the first heading was a section of a real
title that appears later.
"""

import pytest

from services.common.chunking import Block
from services.ingest.contextualize import pick_title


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
