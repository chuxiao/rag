"""Ingest layer 1 — the format router (Task 6, controller ruling 1).

One entry point per input shape, one output type for every parser: a list of
``services.common.chunking.Block`` (heading | para | table | code).

Routing (fail-closed):
    .md/.markdown  read as text: ATX headings, fenced/indented code, pipe
                   tables, blank-line paragraphs
    .txt           blank-line paragraphs only (no heading structure)
    .html/.htm     stdlib HTMLParser DOM walk (headings/paragraphs/pre ->
                   code, tables -> pipe-table text)
    .pdf/.docx     Docling DocumentConverter -> Blocks (weights download from
                   the HF mirror on first use; OCR off — samples are digital
                   text PDFs)
    anything else  REJECT: log a warning and raise UnknownFormatError BEFORE
                   anything is written anywhere (PG / MinIO / Milvus)

Docling note: its layout lines split flow text at visual line ends (e.g.
"员工在 OA" | "系统填写报销单..."), so consecutive plain-text fragments are
re-joined until a sentence-terminal punctuation mark is seen. This
reconstructs the logical paragraph without inventing content.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from services.common.chunking import Block

logger = logging.getLogger(__name__)

TEXT_FORMATS = {".md", ".markdown", ".txt", ".html", ".htm"}
DOCLING_FORMATS = {".pdf", ".docx"}
KNOWN_FORMATS = TEXT_FORMATS | DOCLING_FORMATS


class UnknownFormatError(ValueError):
    """Raised for extensions the router does not accept (fail-closed)."""


def parse_file(path: Path | str) -> list[Block]:
    """Parse a file into Blocks via the format router. Raises
    UnknownFormatError for unsupported extensions."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in DOCLING_FORMATS:
        return _parse_docling(path)
    return parse_bytes(path.read_bytes(), ext)


def parse_bytes(data: bytes, ext: str) -> list[Block]:
    """Parse raw bytes for the TEXT formats (md / txt / html). Binary formats
    (.pdf/.docx) need their real file on disk — use parse_file for those."""
    ext = ext.lower()
    if ext not in KNOWN_FORMATS:
        logger.warning("ingest rejected unknown extension %r (fail-closed)", ext)
        raise UnknownFormatError(f"unsupported document extension: {ext!r}")
    if ext in DOCLING_FORMATS:
        raise ValueError(f"{ext} is a binary format: use parse_file(path), not parse_bytes")
    text = data.decode("utf-8")
    if ext == ".txt":
        return _parse_txt(text)
    if ext in {".html", ".htm"}:
        return _parse_html(text)
    return _parse_markdown(text)


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)\s*(\S*)\s*$")
_INDENT_CODE_RE = re.compile(r"^(?:    |\t)+")


def _parse_markdown(text: str) -> list[Block]:
    blocks: list[Block] = []
    para: list[str] = []
    lines = text.splitlines()

    def flush_para() -> None:
        if para:
            joined = "\n".join(para).strip()
            if joined:
                blocks.append(Block(type="para", text=joined))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        fence = _FENCE_RE.match(line)
        if fence:
            flush_para()
            marker = fence.group(1)
            inner: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(marker[:3]):
                inner.append(lines[i])
                i += 1
            i += 1  # skip the closing fence (or EOF)
            blocks.append(Block(type="code", text="\n".join(inner).strip("\n")))
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            flush_para()
            blocks.append(Block(type="heading", text=heading.group(2), level=len(heading.group(1))))
            i += 1
            continue

        if stripped.startswith("|"):
            pipe_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                pipe_lines.append(lines[i].strip())
                i += 1
            if any(_is_table_separator(l) for l in pipe_lines[1:]):
                flush_para()
                blocks.append(Block(type="table", text="\n".join(pipe_lines)))
            else:
                para.extend(pipe_lines)  # pipes without a separator: plain text
            continue

        if not stripped:
            flush_para()
            i += 1
            continue

        # Indented code: 4+ spaces / tab on a line that starts a new block
        # (a continuation line of an open paragraph stays part of that paragraph).
        if _INDENT_CODE_RE.match(line) and not para:
            code_lines: list[str] = []
            while i < len(lines) and (not lines[i].strip() or _INDENT_CODE_RE.match(lines[i])):
                code_lines.append(lines[i])
                i += 1
            blocks.append(Block(type="code", text=_strip_common_indent(code_lines)))
            continue

        para.append(stripped)
        i += 1

    flush_para()
    return blocks


def _is_table_separator(line: str) -> bool:
    cells = [c.strip() for c in line.strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def _strip_common_indent(lines: list[str]) -> str:
    indents = [len(m.group(0)) for l in lines if (m := _INDENT_CODE_RE.match(l))]
    width = min(indents) if indents else 0
    return "\n".join(l[width:] if len(l) >= width else l.lstrip() for l in lines).strip("\n")


# --------------------------------------------------------------------------- #
# Plain text: blank-line paragraphs, no heading structure
# --------------------------------------------------------------------------- #


def _parse_txt(text: str) -> list[Block]:
    blocks: list[Block] = []
    for chunk in re.split(r"\n\s*\n", text):
        body = chunk.strip()
        if body:
            blocks.append(Block(type="para", text=body))
    return blocks


# --------------------------------------------------------------------------- #
# HTML: stdlib DOM walk (no third-party dependency needed)
# --------------------------------------------------------------------------- #

_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_PARA_TAGS = {"p", "li", "blockquote", "dd", "dt"}
_SKIP_TAGS = {"script", "style", "head", "title"}  # containers with end tags
_VOID_TAGS = {"meta", "link", "base", "br", "img", "hr", "input"}  # no end tag!


def _parse_html(text: str) -> list[Block]:
    from html.parser import HTMLParser

    class _DOMWalker(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.blocks: list[Block] = []
            self._mode: str | None = None  # heading | para | code | table
            self._level = 0
            self._buf: list[str] = []
            self._rows: list[list[str]] = []
            self._row: list[str] | None = None
            self._cell: list[str] | None = None
            self._skip_depth = 0

        def _flush_block(self) -> None:
            content = "".join(self._buf).strip()
            self._buf = []
            if self._mode == "heading" and content:
                self.blocks.append(Block(type="heading", text=content, level=self._level))
            elif self._mode == "para" and content:
                self.blocks.append(Block(type="para", text=content))
            elif self._mode == "code":
                self.blocks.append(Block(type="code", text=content))
            self._mode = None

        def handle_starttag(self, tag, attrs):
            tag = tag.lower()
            if tag in _VOID_TAGS:
                # Void elements never receive an end tag — track nothing.
                if tag == "br" and not self._skip_depth and self._mode in {"para", "heading", "code"}:
                    self._buf.append("\n")
                return
            if tag in _SKIP_TAGS:
                self._skip_depth += 1
                return
            if self._skip_depth:
                return
            if tag in _HEADING_TAGS:
                self._flush_block()
                self._mode, self._level = "heading", _HEADING_TAGS[tag]
            elif tag == "pre":
                self._flush_block()
                self._mode = "code"
            elif tag in _PARA_TAGS:
                self._flush_block()
                self._mode = "para"
            elif tag == "table":
                self._flush_block()
                self._mode, self._rows = "table", []
            elif tag == "tr":
                self._row = []
            elif tag in {"td", "th"}:
                self._cell = []

        def handle_endtag(self, tag):
            tag = tag.lower()
            if tag in _SKIP_TAGS:
                self._skip_depth = max(0, self._skip_depth - 1)
                return
            if self._skip_depth:
                return
            if tag in _HEADING_TAGS or tag in _PARA_TAGS or tag == "pre":
                self._flush_block()
            elif tag in {"td", "th"} and self._row is not None and self._cell is not None:
                self._row.append(" ".join("".join(self._cell).split()))
                self._cell = None
            elif tag == "tr" and self._row is not None:
                if self._row:
                    self._rows.append(self._row)
                self._row = None
            elif tag == "table" and self._mode == "table":
                self._mode = None
                if self._rows:
                    self.blocks.append(Block(type="table", text=_rows_to_pipe_table(self._rows)))
                self._rows = []

        def handle_data(self, data):
            if self._skip_depth:
                return
            if self._mode in {"heading", "para", "code"}:
                self._buf.append(data)
            elif self._mode == "table" and self._cell is not None:
                self._cell.append(data)

        def close(self) -> None:  # also flush a block left open at EOF
            self._flush_block()
            if self._rows:
                self.blocks.append(Block(type="table", text=_rows_to_pipe_table(self._rows)))
            super().close()

    walker = _DOMWalker()
    walker.feed(text)
    walker.close()
    return walker.blocks


def _rows_to_pipe_table(rows: list[list[str]]) -> str:
    """Render DOM table rows as a pipe table (same shape the .md parser emits)."""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(r) + " |" for r in norm]
    out.insert(1, "|" + "|".join("---" for _ in range(width)) + "|")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Docling: PDF / DOCX -> Blocks
# --------------------------------------------------------------------------- #

_converter = None  # DocumentConverter singleton: model load happens once


def _get_converter():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter

        _converter = DocumentConverter()
    return _converter


_TERMINAL = tuple("。？！；!?;…")


def _parse_docling(path: Path) -> list[Block]:
    """DoclingDocument -> Blocks. Table -> whole pipe-table Block; section
    headers -> heading Blocks; plain-text fragments are re-joined into
    paragraphs until a sentence-terminal mark (see module docstring)."""
    from docling_core.types.doc.document import (
        CodeItem,
        SectionHeaderItem,
        TableItem,
        TextItem,
    )

    result = _get_converter().convert(str(path))
    doc = result.document

    blocks: list[Block] = []
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            joined = "".join(para_buf).strip()
            if joined:
                blocks.append(Block(type="para", text=joined))
            para_buf.clear()

    for item, level in doc.iterate_items():
        if isinstance(item, TableItem):
            flush_para()
            blocks.append(Block(type="table", text=item.export_to_markdown(doc=doc).strip()))
            continue

        text = getattr(item, "text", None)
        if not (text and text.strip()):
            continue  # pictures, empty items, ...

        if isinstance(item, SectionHeaderItem):
            flush_para()
            blocks.append(Block(type="heading", text=text.strip(), level=max(1, int(level or 1))))
        elif isinstance(item, CodeItem):
            flush_para()
            blocks.append(Block(type="code", text=text.strip()))
        elif isinstance(item, TextItem):  # TextItem and its ListItem subclass
            fragment = text.strip()
            if para_buf:
                # ASCII/ASCII boundary takes a space; CJK joins directly.
                sep = " " if para_buf[-1][-1].isascii() and fragment[0].isascii() else ""
                para_buf.append(sep)
            para_buf.append(fragment)
            if fragment.endswith(_TERMINAL):
                flush_para()
        # other item kinds (key-values, formulas, forms) are out of scope
    flush_para()
    return blocks
