"""Contextual prefixes (Task 6, controller ruling 6 / design §3.3, 分层增强).

Tier ① — document-level (`make_prefix`): one Ollama chat call PER DOCUMENT —
not per chunk: the model only supplies deterministic background (出处 / 时间 /
主体 / 章节位置), never inference. The prefix is prepended to EVERY chunk of
that document for the embedding input AND the stored text (PG text column and
Milvus text field store the SAME final text — single source of truth,
recorded decision).

Tier ② — chunk-level (`make_chunk_prefixes`, design §3.3 ②): ONLY chunks
flagged by `flag_risky` heuristics (过短 / 含指代词 / 跨章节引用, design
expects ~10%) get their own LLM call; the prefix STACKS after the doc-level
prefix (`compose_final_text`) — it resolves chunk-internal anaphora that a
document summary cannot. Same R2 discipline as tier ①: never raises, degrades
to "". Short-circuit rule: one transport failure marks the client dead for the
REST of the document, so a downed Ollama costs at most ONE timeout per doc,
not one per flagged chunk. The word lists below are deliberately conservative
(fewer false flags = less LLM spend); before widening them, check the live
`chunks_prefixed / chunks_written` ratio from `make ingest` against the ~10%
design expectation.

R2 discipline: degradation must not block. Ollama unreachable / timeout /
non-200 / empty answer -> prefix "" and ingest continues. `think: false`
disables qwen3's thinking pass so the answer is the bare annotation; any
leaked <think> block is stripped as belt-and-braces.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from services.common.chunking import Block, Chunk, estimate_tokens
from services.common.ollama import OllamaClient

logger = logging.getLogger(__name__)

PREFIX_TIMEOUT_S = 30.0
PREFIX_MAX_CHARS = 100
_BODY_LIMIT = 4000  # chars of document text shown to the model

_PROMPT = (
    "你是企业知识库的文档背景标注器。请只依据下面的文档原文，补充检索块所需的确定性背景："
    "出处（文档标题）、时间、主体、章节位置。\n"
    "要求：\n"
    "1. 不得推断、不得编造原文没有的任何信息；\n"
    "2. 只输出一段不超过 60 字的中文短语，该短语将拼接在每个检索块正文之前；\n"
    "3. 若原文与标题/章节信息不一致，或信息不足以确定背景，输出空字符串。\n\n"
    "候选标题（可能只是章节名或文件名，与原文不符时忽略）：{title}\n"
    "文档原文（节选）：\n{body}"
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

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def pick_title(blocks: Sequence[Block], fallback: str) -> str:
    """Doc-title heuristic: the first heading is the title ONLY IF no heading
    at the same or a shallower level appears after it — a title is unique at
    its level, so a repeated level marks section headings, and a later
    shallower heading proves the first heading was a section of a real title
    further down. Otherwise return `fallback` (usually path.stem).

    Accepted false negative: `# Title` followed by a same-level `# Appendix`
    falls back — traded against the "## 背景" misjudgment (see
    tests/test_contextualize.py for the pinned shapes).
    """
    headings = [(b.level or 1, b.text) for b in blocks if b.type == "heading"]
    if not headings:
        return fallback
    level0, text0 = headings[0]
    if all(level > level0 for level, _ in headings[1:]):
        return text0
    return fallback


def make_prefix(doc_text: str, *, doc_title: str = "", timeout: float = PREFIX_TIMEOUT_S) -> str:
    """Return the document-level prefix, or "" on any degradation (never raises)."""
    prompt = _PROMPT.format(title=doc_title or "（未提供）", body=doc_text[:_BODY_LIMIT])
    client = OllamaClient(timeout=timeout)  # the shared chat client (Task 7 ruling 5)
    try:
        content = client.chat(
            [{"role": "user", "content": prompt}],
            options={"think": False},  # top-level payload key, as verified in Task 6
        )
    except Exception as exc:  # transport / HTTP / shape errors -> degrade
        logger.warning("contextualize degraded (Ollama %s): %s", client.base_url, exc)
        return ""
    return _clean(content or "")  # proxy backends may answer content=null


def _clean(content: str) -> str:
    """Strip thinking blocks, collapse to a single line, cap the length."""
    text = _THINK_RE.sub("", content)
    if "<think>" in text:  # unterminated think block: nothing usable
        return ""
    text = " ".join(text.split()).strip()
    return text[:PREFIX_MAX_CHARS]


# --------------------------------------------------------------------------- #
# Tier 2: chunk-level prefix (design §3.3 ②)
# --------------------------------------------------------------------------- #

SHORT_CHUNK_TOKENS = 64.0  # ≈100 chars (chars/1.6 tokenizer): degenerate block

# Deliberately conservative lists (see module docstring before widening).
_ANAPHORA_RE = re.compile(
    r"(该公司|该单位|该部门|该员工|该客户|该制度|该规定|该办法|该标准|该方案|该项目|该系统|"
    r"该文件|该报告|上述|前述|以上条款|以下条款|这意味着|据此|对此)"
)
_CROSS_REF_RE = re.compile(
    r"(参见|详见|另见|见第[一二三四五六七八九十百0-9０-９]{1,4}[章节条款部分]|"
    r"第[一二三四五六七八九十百0-9０-９]{1,4}[章节条款部分](的)?(规定|要求|所述|内容))"
)


def flag_risky(chunk: Chunk) -> str | None:
    """Heuristic gate for tier ②: why this chunk needs its own context prefix,
    or None if the doc-level prefix already covers it. Order short -> anaphora
    -> cross_ref; one tag is enough (it feeds logs, not logic)."""
    if estimate_tokens(chunk.text) < SHORT_CHUNK_TOKENS:
        return "short"
    if _ANAPHORA_RE.search(chunk.text):
        return "anaphora"
    if _CROSS_REF_RE.search(chunk.text):
        return "cross_ref"
    return None


def make_chunk_prefixes(
    chunks: Sequence[Chunk],
    *,
    doc_title: str = "",
    doc_excerpt: str = "",
    timeout: float = PREFIX_TIMEOUT_S,
) -> list[str]:
    """One prefix per flagged chunk, "" elsewhere; aligned with `chunks`.
    Never raises (R2): any exception marks the client dead and every remaining
    flagged chunk degrades to "" — a downed Ollama costs ONE timeout per doc."""
    flags = [flag_risky(chunk) for chunk in chunks]
    flagged = sum(1 for flag in flags if flag)
    if not flagged:
        return [""] * len(chunks)

    client = OllamaClient(timeout=timeout)
    dead = False
    prefixes: list[str] = []
    for chunk, flag in zip(chunks, flags):
        if not flag or dead:
            prefixes.append("")
            continue
        prompt = _CHUNK_PROMPT.format(
            title=doc_title or "（未提供）",
            heading_path=" > ".join(chunk.heading_path) or "（无）",
            doc_excerpt=doc_excerpt[:_BODY_LIMIT],
            chunk_text=chunk.text,
        )
        try:
            content = client.chat(
                [{"role": "user", "content": prompt}],
                options={"think": False},
            )
        except Exception as exc:  # transport / HTTP / shape errors -> degrade
            dead = True
            logger.warning("chunk contextualize degraded (Ollama %s): %s", client.base_url, exc)
            prefixes.append("")
            continue
        prefixes.append(_clean(content or ""))  # proxy backends may answer null

    filled = sum(1 for prefix in prefixes if prefix)
    logger.info("chunk prefixes: %d/%d chunks flagged, %d filled", flagged, len(chunks), filled)
    return prefixes


def compose_final_text(doc_prefix: str, chunk_prefix: str, body: str) -> str:
    """Stack doc-level then chunk-level prefix before the body; a prefixless
    chunk's final text is byte-identical to its raw body (idempotent re-ingest
    and no-spurious-diff discipline)."""
    parts = [prefix for prefix in (doc_prefix, chunk_prefix) if prefix]
    return "\n".join([*parts, body])
