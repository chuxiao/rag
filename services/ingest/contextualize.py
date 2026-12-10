"""Document-level contextual prefix (Task 6, controller ruling 6 / design §3.3).

One Ollama chat call PER DOCUMENT — not per chunk: the model only supplies
deterministic background (出处 / 时间 / 主体 / 章节位置), never inference. The
prefix is prepended to EVERY chunk of that document for the embedding input
AND the stored text (PG text column and Milvus text field store the SAME
final text — single source of truth, recorded decision).

R2 discipline: degradation must not block. Ollama unreachable / timeout /
non-200 / empty answer -> prefix "" and ingest continues. `think: false`
disables qwen3's thinking pass so the answer is the bare annotation; any
leaked <think> block is stripped as belt-and-braces.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from services.common.chunking import Block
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
    return _clean(content)


def _clean(content: str) -> str:
    """Strip thinking blocks, collapse to a single line, cap the length."""
    text = _THINK_RE.sub("", content)
    if "<think>" in text:  # unterminated think block: nothing usable
        return ""
    text = " ".join(text.split()).strip()
    return text[:PREFIX_MAX_CHARS]
