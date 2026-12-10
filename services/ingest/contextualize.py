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

import httpx

from services.common.settings import settings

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
    "文档标题：{title}\n"
    "文档原文（节选）：\n{body}"
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def make_prefix(doc_text: str, *, doc_title: str = "", timeout: float = PREFIX_TIMEOUT_S) -> str:
    """Return the document-level prefix, or "" on any degradation (never raises)."""
    prompt = _PROMPT.format(title=doc_title or "（未提供）", body=doc_text[:_BODY_LIMIT])
    try:
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            # trust_env=False: this Mac's system proxy settings hijack localhost
            # httpx calls (observed in Task 4: connect refused -> 60s hang).
            response = client.post(
                f"{settings.OLLAMA_BASE}/api/chat",
                json={
                    "model": settings.OLLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                },
            )
        response.raise_for_status()
        content = response.json()["message"]["content"]
    except Exception as exc:  # transport / HTTP / shape errors -> degrade
        logger.warning("contextualize degraded (Ollama %s): %s", settings.OLLAMA_BASE, exc)
        return ""
    return _clean(content)


def _clean(content: str) -> str:
    """Strip thinking blocks, collapse to a single line, cap the length."""
    text = _THINK_RE.sub("", content)
    if "<think>" in text:  # unterminated think block: nothing usable
        return ""
    text = " ".join(text.split()).strip()
    return text[:PREFIX_MAX_CHARS]
