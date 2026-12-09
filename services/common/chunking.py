"""Structure-aware chunking (Task 5) — pure logic, no I/O, no models.

Turns parser Blocks into embeddable Chunks per design §3.2 and the plan's
Task 5 contract:

- ``Block{type: heading|para|table|code, text, level}`` — produced by the
  Task 6 parser; this module only consumes them.
- ``Chunk{text, seq, heading_path, kind, low_confidence}`` — seq is a
  0-based document-global counter (``chunks[i].seq == i``).
- Target 256–1024 tokens per chunk; token estimate = chars / 1.6 (simplified
  tokenizer — avoids loading real tokenizer weights inside containers).
- Heading blocks never become chunks; every content chunk inherits the path
  of the headings above it, e.g. ``["第三章 休假制度", "年假规定"]``.
- Tables never split: one whole chunk with the heading path attached. A table
  over MAX_CHUNK_TOKENS is malformed input (cross-page/parser artifacts): it
  stays one whole chunk and is marked ``low_confidence`` — never dropped,
  never split mid-table (plan Review Focus #4 / R1).
- Code blocks are independent: never split, never merged with paragraphs. An
  oversized code block stays whole WITHOUT the low_confidence flag — a long
  code sample is legitimate content, unlike an oversized table.
- Overlap applies to paragraph splits only (tables/code never split, so never
  overlap): ~15% of the previous piece's tokens (midpoint of the pinned
  10–20% band), carried at sentence boundaries. When not even one sentence
  fits the band (giant run-on sentence), the transition carries no overlap
  rather than cutting mid-sentence.
- Parser-marked low_confidence is preserved through every split: all chunks
  from a flagged block inherit the flag. When packing several paragraphs into
  one chunk, the chunk is flagged if ANY member paragraph is flagged —
  conservative, so a suspect block can never lose its mark.

``meta: DocMeta`` is accepted per the plan's signature; doc-level fields
(doc_id / version / ACL / effective window) are attached by the ingest
writer (Task 6) at write time, so chunking itself stays pure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CHARS_PER_TOKEN = 1.6  # pinned simplified tokenizer (brief: 字符数/1.6)
MIN_CHUNK_TOKENS = 256.0
MAX_CHUNK_TOKENS = 1024.0
OVERLAP_RATIO = 0.15  # midpoint of the pinned 10–20% band

_BLOCK_TYPES = {"heading", "para", "table", "code"}

# Sentences end at 。？！；!?; or a newline; the delimiter stays attached to
# the sentence so that joining units reconstructs the original text exactly.
_SENTENCE_RE = re.compile(r"[^。？！!?;\n]*(?:[。？！!?;\n]+|$)")


@dataclass
class Block:
    """One parsed structural unit (Task 6 parser output)."""

    type: str  # "heading" | "para" | "table" | "code"
    text: str
    level: int | None = None  # heading depth, 1-based; required for headings
    low_confidence: bool = False  # parser marks suspect blocks (R1)


@dataclass
class Chunk:
    """One embeddable chunk (chunk_document output)."""

    text: str
    seq: int
    heading_path: list[str] = field(default_factory=list)
    kind: str = "para"  # "para" | "table" | "code"
    low_confidence: bool = False


@dataclass
class DocMeta:
    """Document-level context passed through the pipeline (opaque here)."""

    doc_id: str = ""
    version: int = 1
    language: str = "zh"


def estimate_tokens(text: str) -> float:
    """Simplified tokenizer: chars / 1.6 (pinned by the plan brief)."""
    return len(text) / CHARS_PER_TOKEN


def chunk_document(blocks: list[Block], meta: DocMeta) -> list[Chunk]:
    """Chunk parsed blocks into structural-aware chunks (pure function)."""
    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []  # (level, text) stack of open headings
    seq = 0

    # Paragraph packing state: consecutive small paragraphs under one heading
    # accumulate until the 256-token target, flushed before crossing 1024.
    pending: list[str] = []
    pending_tokens = 0.0
    pending_flag = False
    pending_path: list[str] = []

    def current_path() -> list[str]:
        return [text for _, text in path]

    def flush() -> None:
        nonlocal seq, pending, pending_tokens, pending_flag, pending_path
        if not pending:
            return
        chunks.append(
            Chunk(
                text="\n".join(pending),
                seq=seq,
                heading_path=pending_path,
                kind="para",
                low_confidence=pending_flag,
            )
        )
        seq += 1
        pending, pending_tokens, pending_flag, pending_path = [], 0.0, False, []

    for block in blocks:
        _validate(block)
        if not block.text.strip():
            continue

        if block.type == "heading":
            flush()
            level = block.level or 1
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, block.text))

        elif block.type == "para":
            tokens = estimate_tokens(block.text)
            if tokens > MAX_CHUNK_TOKENS:
                flush()
                for piece in _split_paragraph(block.text):
                    chunks.append(
                        Chunk(
                            text=piece,
                            seq=seq,
                            heading_path=current_path(),
                            kind="para",
                            low_confidence=block.low_confidence,
                        )
                    )
                    seq += 1
            else:
                if pending and pending_tokens + tokens > MAX_CHUNK_TOKENS:
                    flush()
                if pending:
                    pending_flag = pending_flag or block.low_confidence
                else:
                    pending_path = current_path()
                    pending_flag = block.low_confidence
                pending.append(block.text)
                pending_tokens += tokens
                if pending_tokens >= MIN_CHUNK_TOKENS:
                    flush()

        elif block.type == "table":
            flush()
            oversized = estimate_tokens(block.text) > MAX_CHUNK_TOKENS
            chunks.append(
                Chunk(
                    text=block.text,
                    seq=seq,
                    heading_path=current_path(),
                    kind="table",
                    low_confidence=block.low_confidence or oversized,
                )
            )
            seq += 1

        else:  # "code"
            flush()
            chunks.append(
                Chunk(
                    text=block.text,
                    seq=seq,
                    heading_path=current_path(),
                    kind="code",
                    low_confidence=block.low_confidence,
                )
            )
            seq += 1

    flush()
    return chunks


def _validate(block: Block) -> None:
    """Fail loudly on malformed blocks rather than silently mis-chunking."""
    if block.type not in _BLOCK_TYPES:
        raise ValueError(f"unknown block type: {block.type!r}")
    if block.type == "heading":
        if not isinstance(block.level, int) or isinstance(block.level, bool) or block.level < 1:
            raise ValueError(f"heading block needs an int level >= 1, got {block.level!r}")


def _split_paragraph(text: str) -> list[str]:
    """Split an over-max paragraph at sentence boundaries, carrying ~15% of
    each closed piece's tokens as the next piece's leading overlap."""
    atoms: list[str] = []
    for unit in (m for m in _SENTENCE_RE.finditer(text) if m.group()):
        if estimate_tokens(unit.group()) <= MAX_CHUNK_TOKENS:
            atoms.append(unit.group())
        else:
            # Pathological run-on sentence: hard-slice into sub-max slabs so
            # the ceiling still holds (no overlap across slabs — cutting
            # mid-sentence on purpose would be worse).
            slab_chars = int(MAX_CHUNK_TOKENS / 2 * CHARS_PER_TOKEN)
            s = unit.group()
            atoms.extend(s[i : i + slab_chars] for i in range(0, len(s), slab_chars))

    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0.0
    for unit in atoms:
        unit_tokens = estimate_tokens(unit)
        if current and current_tokens + unit_tokens > MAX_CHUNK_TOKENS:
            carry = _overlap_tail(current)
            carry_tokens = estimate_tokens("".join(carry))
            if carry_tokens + unit_tokens > MAX_CHUNK_TOKENS:
                carry, carry_tokens = [], 0.0  # never emit an overlap-only piece
            pieces.append("".join(current))
            current, current_tokens = carry, carry_tokens
        current.append(unit)
        current_tokens += unit_tokens
    if current:
        pieces.append("".join(current))
    return pieces


def _overlap_tail(units: list[str]) -> list[str]:
    """Trailing whole sentences of a closed piece within the overlap budget."""
    budget = OVERLAP_RATIO * estimate_tokens("".join(units))
    tail: list[str] = []
    taken = 0.0
    for unit in reversed(units):
        size = estimate_tokens(unit)
        if taken + size > budget:
            break
        tail.append(unit)
        taken += size
    tail.reverse()
    return tail
