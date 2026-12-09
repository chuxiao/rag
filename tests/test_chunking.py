"""Unit tests for the structure-aware chunking module (Task 5).

Pure logic: no docker, no DB, no model service — runs anywhere pytest runs.
Pins (plan Task 5 + design §3.2 + controller rulings):

- target 256–1024 tokens per chunk; token estimate = chars / 1.6
- overlap 10–20% on paragraph splits only, at sentence boundaries
- heading blocks never become chunks; content chunks inherit the heading path
  of the headings above them (e.g. ["第三章 休假制度", "年假规定"])
- type=table never splits: whole table = one chunk with heading_path attached;
  a malformed table over 1024 tokens stays whole and is marked low_confidence
  (R1 / Review Focus #4: never dropped, never split mid-table)
- code blocks are independent chunks (never split, never merged)
- parser-marked low_confidence survives every split: all chunks of a flagged
  block inherit the flag
"""

import pytest

from services.common.chunking import Block, DocMeta, chunk_document, estimate_tokens

MAX_TOKENS = 1024.0
MIN_TOKENS = 256.0


def est(text: str) -> float:
    """The pinned simplified tokenizer: chars / 1.6."""
    return len(text) / 1.6


def sent(i: int, width: int = 64) -> str:
    """A unique ~64-char sentence ending with 。 (uniqueness via the index)."""
    tail = "年假天数按司龄递增，满一年五天，满十年十天，以人事部口径为准。"
    return f"第{i}条：" + "补" * max(0, width - len(f"第{i}条：{tail}")) + tail


def overlap_prefix(prev: str, nxt: str) -> str:
    """Longest prefix of nxt that is a suffix of prev (the carried overlap)."""
    for k in range(min(len(prev), len(nxt)), 0, -1):
        if prev.endswith(nxt[:k]):
            return nxt[:k]
    return ""


def test_token_estimate_is_chars_over_16():
    assert estimate_tokens("") == 0.0
    assert estimate_tokens("a" * 160) == pytest.approx(100.0)


def test_long_paragraph_splits_at_sentence_boundaries_with_overlap():
    text = "".join(sent(i) for i in range(1, 81))  # ~3200 tokens -> several pieces
    assert est(text) > MAX_TOKENS
    chunks = chunk_document(
        [Block(type="heading", text="员工手册", level=1), Block(type="para", text=text)],
        DocMeta(doc_id="d1"),
    )
    paras = [c for c in chunks if c.kind == "para"]
    assert len(paras) >= 3, "long paragraph must be split, not kept whole"
    for c in paras:
        assert est(c.text) <= MAX_TOKENS, "split piece exceeds the 1024-token ceiling"
        assert c.heading_path == ["员工手册"]
        assert c.low_confidence is False
        assert c.text.endswith("。"), "split must land on a sentence boundary"
    assert [c.seq for c in chunks] == list(range(len(chunks)))
    # overlap: each piece starts with a 10–20% tail of the previous piece
    for a, b in zip(paras, paras[1:]):
        ov = overlap_prefix(a.text, b.text)
        assert ov, "no overlap between consecutive split pieces"
        frac = est(ov) / est(a.text)
        assert 0.10 <= frac <= 0.20, f"overlap {frac:.2%} outside the 10–20% band"
    # removing the carried overlap rebuilds the original paragraph exactly
    rebuilt = paras[0].text + "".join(
        p.text[len(overlap_prefix(q.text, p.text)) :] for q, p in zip(paras, paras[1:])
    )
    assert rebuilt == text


def test_heading_path_inheritance_and_no_heading_chunks():
    blocks = [
        Block(type="para", text="前言：本手册适用全体员工。"),
        Block(type="heading", text="第三章 休假制度", level=1),
        Block(type="heading", text="年假规定", level=2),
        Block(type="para", text="年假需提前三个工作日申请。"),
        Block(type="heading", text="病假规定", level=2),
        Block(type="para", text="病假需提供二级以上医院证明。"),
        Block(type="heading", text="第四章 考勤管理", level=1),
        Block(type="para", text="迟到以月度累计计算。"),
    ]
    chunks = chunk_document(blocks, DocMeta(doc_id="d1"))
    assert all(c.kind != "heading" for c in chunks), "headings must not become chunks"
    assert [c.heading_path for c in chunks] == [
        [],  # before any heading
        ["第三章 休假制度", "年假规定"],
        ["第三章 休假制度", "病假规定"],  # same-level heading replaces the leaf
        ["第四章 考勤管理"],  # higher-level heading pops the whole subtree
    ]
    assert [c.seq for c in chunks] == list(range(len(chunks)))


def test_table_stays_whole_with_heading_path():
    table = "\n".join(
        ["| 假期类型 | 天数 |", "|---|---|", "| 年假 | 5-15 |", "| 病假 | 按医嘱 |", "| 婚假 | 10 |"]
    )
    blocks = [
        Block(type="heading", text="第三章 休假制度", level=1),
        Block(type="para", text="各类假期标准如下表。"),
        Block(type="table", text=table),
        Block(type="para", text="表格以外的补充说明。"),
    ]
    chunks = chunk_document(blocks, DocMeta(doc_id="d1"))
    assert [c.kind for c in chunks] == ["para", "table", "para"], "table must not merge/split"
    tchunk = chunks[1]
    assert tchunk.text == table, "table must be preserved byte-for-byte"
    assert tchunk.heading_path == ["第三章 休假制度"]
    assert tchunk.low_confidence is False


def test_oversized_malformed_table_kept_whole_and_marked_low_confidence():
    rows = [
        f"| 报销项{i} | 上限{i * 100}元 | 需附发票及审批单，跨季度报销不予受理。 |" for i in range(200)
    ]
    table = "\n".join(["| 项目 | 标准 | 说明 |", "|---|---|---|", *rows])
    assert est(table) > MAX_TOKENS  # malformed by the 1024-token rule
    chunks = chunk_document(
        [Block(type="heading", text="第五章 报销", level=1), Block(type="table", text=table)],
        DocMeta(doc_id="d1"),
    )
    assert len(chunks) == 1, "oversized table must be kept, not dropped or split"
    c = chunks[0]
    assert c.kind == "table"
    assert c.text == table
    assert c.low_confidence is True  # flagged for review (R1), never silent
    assert c.heading_path == ["第五章 报销"]
    assert c.seq == 0


def test_low_confidence_flag_is_preserved_through_splits():
    long_para = "".join(sent(i) for i in range(1, 81))  # splits into several pieces
    small_table = "| 状态 | 说明 |\n|---|---|\n| 草稿 | 未生效 |"
    blocks = [
        Block(type="heading", text="第六章 附则", level=1),
        Block(type="table", text=small_table, low_confidence=True),
        Block(type="para", text=long_para, low_confidence=True),
        Block(type="para", text=long_para),  # clean control
    ]
    chunks = chunk_document(blocks, DocMeta(doc_id="d1"))
    table_chunk = next(c for c in chunks if c.kind == "table")
    assert table_chunk.low_confidence is True
    paras = [c for c in chunks if c.kind == "para"]
    assert len(paras) >= 8, "both long paragraphs must split"
    assert all(c.low_confidence for c in paras[:4]), "every split piece inherits the flag"
    assert all(not c.low_confidence for c in paras[4:]), "clean text must stay clean"


def test_low_confidence_survives_paragraph_packing():
    a = "第一段说明年假的申请流程与审批节点。" + "补" * 230
    b = "第二段说明年假的折算规则与比例。" + "补" * 230
    chunks = chunk_document(
        [
            Block(type="heading", text="第八章 附则", level=1),
            Block(type="para", text=a),
            Block(type="para", text=b, low_confidence=True),
        ],
        DocMeta(doc_id="d1"),
    )
    assert len(chunks) == 1, "setup drift: paragraphs should pack into one chunk"
    assert chunks[0].low_confidence is True, "packing must not wash out the flag"


def test_code_block_is_independent():
    code = (
        "def calc_annual_leave(years):\n"
        "    if years >= 10:\n"
        "        return 10\n"
        "    if years >= 1:\n"
        "        return 5\n"
        "    return 0\n"
    )
    blocks = [
        Block(type="heading", text="第七章 工具", level=1),
        Block(type="para", text="年假计算示例如下。"),
        Block(type="code", text=code),
        Block(type="para", text="以上代码仅供参考。"),
    ]
    chunks = chunk_document(blocks, DocMeta(doc_id="d1"))
    assert [c.kind for c in chunks] == ["para", "code", "para"], "code must be its own chunk"
    assert chunks[1].text == code
    assert chunks[1].heading_path == ["第七章 工具"]
    assert "calc_annual_leave" not in chunks[0].text
    assert "calc_annual_leave" not in chunks[2].text


def test_oversized_code_stays_one_whole_chunk():
    code = "\n".join(
        f"x_{i} = compute_step_{i}(payload_{i})  # 步骤说明，保持行足够长以撑大体积" for i in range(120)
    )
    assert est(code) > MAX_TOKENS
    chunks = chunk_document([Block(type="code", text=code)], DocMeta(doc_id="d1"))
    assert len(chunks) == 1 and chunks[0].kind == "code" and chunks[0].text == code
    # a long code sample is legitimate content, not a parse artifact: only
    # oversized TABLES get the malformed-input low_confidence flag
    assert chunks[0].low_confidence is False


def test_short_paragraphs_pack_toward_the_256_token_target():
    a = "第一段说明年假的申请流程与审批节点。" + "补" * 230  # ~151 tokens alone
    b = "第二段说明年假的折算规则与比例。" + "补" * 230
    chunks = chunk_document(
        [
            Block(type="heading", text="第八章 附则", level=1),
            Block(type="para", text=a),
            Block(type="para", text=b),
        ],
        DocMeta(doc_id="d1"),
    )
    assert len(chunks) == 1, "small paragraphs under one heading should pack"
    assert MIN_TOKENS <= est(chunks[0].text) <= MAX_TOKENS
    assert chunks[0].kind == "para"
    assert chunks[0].heading_path == ["第八章 附则"]


def test_seq_numbering_is_sequential_across_block_kinds():
    blocks = [
        Block(type="para", text="开头段落。"),
        Block(type="table", text="| A | B |\n|---|---|\n| 1 | 2 |"),
        Block(type="code", text="print('hi')\n"),
        Block(type="para", text="结尾段落。"),
    ]
    chunks = chunk_document(blocks, DocMeta(doc_id="d1"))
    assert [c.kind for c in chunks] == ["para", "table", "code", "para"]
    assert [c.seq for c in chunks] == list(range(len(chunks)))


def test_empty_and_malformed_inputs():
    assert chunk_document([], DocMeta(doc_id="d1")) == []
    assert chunk_document([Block(type="para", text="  \n "), Block(type="table", text="")],
                          DocMeta(doc_id="d1")) == []
    with pytest.raises(ValueError):
        chunk_document([Block(type="verse", text="未知类型")], DocMeta(doc_id="d1"))
