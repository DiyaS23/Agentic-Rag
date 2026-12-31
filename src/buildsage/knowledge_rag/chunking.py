"""Task 12.4: Markdown normalization and the section chunker.

* Guides and incidents are split by heading. The chunk keeps the heading path, for example
  ``Causes > Cause: Mock not configured``. For an incident every ``##`` field (Symptoms, Error
  Signature, Root Cause, ...) is one section, so each field group is its own chunk.
* A section longer than ``max_chunk_chars`` is split at paragraph boundaries. A paragraph that is
  still too long is split at line boundaries, and a single line that is too long is cut.
* A chunk's text is always a contiguous slice of its section text (property 15), and every chunk
  keeps its ``doc_id`` and section path.
* A ``#`` inside a fenced code block is not a heading, so pasted logs cannot create sections.

The text is untrusted. The chunker only splits it.
"""

from __future__ import annotations

import re
from typing import Final

from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.models import (
    GUIDE_SECTIONS,
    INCIDENT_SECTIONS,
    Chunk,
    IngestionWarning,
    KnowledgeDocument,
    Section,
)

_FENCE: Final = re.compile(r"^\s*(```|~~~)")
_HEADING: Final = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_CONTROL: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PARAGRAPH_BREAK: Final = re.compile(r"\n{2,}")
OVERVIEW: Final = "Overview"


def normalize_markdown(text: str) -> str:
    """Normalize line endings and whitespace and remove control characters.

    Idempotent: normalizing normalized text changes nothing.
    """
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")


def split_sections(body: str) -> list[Section]:
    """Split a normalized or raw body into sections by heading.

    The level-1 heading is the document title and does not enter the path. Text before the first
    heading belongs to the section ``Overview``. Repeated heading paths get a numeric suffix so
    every section path is unique within a document.
    """
    stack: list[tuple[int, str]] = []
    path: tuple[str, ...] = (OVERVIEW,)
    buffer: list[str] = []
    sections: list[Section] = []
    used: dict[tuple[str, ...], int] = {}
    emitted: set[tuple[str, ...]] = set()
    in_fence = False

    def flush() -> None:
        text = "\n".join(buffer).strip("\n").strip()
        buffer.clear()
        if not text:
            return
        count = used.get(path, 0) + 1
        final = path if count == 1 else (*path[:-1], f"{path[-1]} ({count})")
        # A real heading can already be called "Fix (2)", so keep counting until the path is new.
        while final in emitted:
            count += 1
            final = (*path[:-1], f"{path[-1]} ({count})")
        used[path] = count
        emitted.add(final)
        sections.append(Section(path=final, text=text))

    for line in normalize_markdown(body).split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue
        match = None if in_fence else _HEADING.match(line)
        if match is None:
            buffer.append(line)
            continue
        flush()
        level, title = len(match.group(1)), match.group(2).strip()
        if level == 1:
            stack = []
            path = (OVERVIEW,)
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = tuple(t for _, t in stack)
    flush()
    return sections


def _line_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Spans of the lines inside ``text[start:end]``."""
    spans: list[tuple[int, int]] = []
    position = start
    while position < end:
        newline = text.find("\n", position, end)
        stop = end if newline == -1 else newline
        spans.append((position, stop))
        position = stop + 1
    return spans


def _pack(text: str, spans: list[tuple[int, int]], limit: int) -> list[tuple[int, int]]:
    """Greedily join consecutive spans into ranges of at most ``limit`` characters."""
    ranges: list[tuple[int, int]] = []
    current: tuple[int, int] | None = None
    for start, end in spans:
        if current is None:
            current = (start, end)
        elif end - current[0] <= limit:
            current = (current[0], end)
        else:
            ranges.append(current)
            current = (start, end)
    if current is not None:
        ranges.append(current)
    return ranges


def _cut_long_line(text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Cut one over-long line at whitespace, so words stay whole.

    A cut is made at the last whitespace in the second half of the allowed width. A "word" longer
    than that (for example a minified blob) is cut at ``limit`` characters.
    """
    pieces: list[tuple[int, int]] = []
    position = start
    while end - position > limit:
        window_end = position + limit
        cut = max(
            text.rfind(" ", position, window_end + 1), text.rfind("\t", position, window_end + 1)
        )
        if cut <= position + limit // 2:
            pieces.append((position, window_end))
            position = window_end
        else:
            pieces.append((position, cut))
            position = cut + 1
    if position < end:
        pieces.append((position, end))
    return pieces


def split_text(text: str, limit: int) -> list[str]:
    """Split ``text`` into contiguous slices of at most ``limit`` characters.

    Splits at paragraph boundaries first, then at line boundaries, then inside a line. Every slice
    is a substring of ``text``, and no slice is empty or blank.
    """
    if len(text) <= limit:
        return [text] if text.strip() else []
    paragraphs: list[tuple[int, int]] = []
    position = 0
    for match in _PARAGRAPH_BREAK.finditer(text):
        paragraphs.append((position, match.start()))
        position = match.end()
    paragraphs.append((position, len(text)))
    pieces: list[tuple[int, int]] = []
    for start, end in _pack(text, [p for p in paragraphs if p[1] > p[0]], limit):
        if end - start <= limit:
            pieces.append((start, end))
            continue
        for lstart, lend in _pack(text, _line_spans(text, start, end), limit):
            if lend - lstart <= limit:
                pieces.append((lstart, lend))
            else:
                pieces.extend(_cut_long_line(text, lstart, lend, limit))
    return [text[a:b] for a, b in pieces if text[a:b].strip()]


def chunk_sections(doc_id: str, sections: list[Section], config: KnowledgeRagConfig) -> list[Chunk]:
    """Chunk already-split sections."""
    chunks: list[Chunk] = []
    for section in sections:
        for part, piece in enumerate(split_text(section.text, config.max_chunk_chars)):
            chunks.append(Chunk(doc_id=doc_id, section_path=section.path, part=part, text=piece))
    return chunks


def chunk_document(doc: KnowledgeDocument, config: KnowledgeRagConfig) -> list[Chunk]:
    """Chunk one validated document. Every chunk keeps ``doc.doc_id`` and its section path."""
    return chunk_sections(doc.doc_id, split_sections(doc.body), config)


def completeness_warnings(
    doc: KnowledgeDocument, sections: list[Section]
) -> list[IngestionWarning]:
    """Report recommended sections that a document lacks. Such a document is still ingested."""
    present = {s.path[0].lower() for s in sections}
    expected = INCIDENT_SECTIONS if doc.doc_type == "incident" else GUIDE_SECTIONS
    return [
        IngestionWarning(doc_id=doc.doc_id, message=f"missing recommended section: {name}")
        for name in expected
        if name.lower() not in present
    ]
