"""Chunking stage of the Code-Aware RAG pipeline (requirements 6.3 and 6.4).

Task 9.5: this module has the fallback line-window chunker, the block chunkers for build,
configuration, container and workflow files, and the structural Java chunker (``JavaChunker``,
registered for ``file_kind="java"``). A structural chunker that cannot parse a file raises
``StructureParseError``; the registry then uses the fallback chunker for that file.

Line model (applies to every chunker):
    * Bytes are decoded as UTF-8 with replacement (``decode_text``).
    * Lines end with ``\\n``, ``\\r\\n`` or a lone ``\\r``. Other Unicode separators are not line
      breaks. The last line may have no terminator. ``"a\\n"`` has one line.
    * Line numbers are 1-based. ``line_count`` is the number of lines.
    * ``CodeChunk.text`` is the exact slice of the decoded file made of lines
      ``start_line..end_line``, with each line's original terminator kept. So
      ``"".join(file_lines[start_line - 1:end_line]) == chunk.text``.

Invariants for every chunk:
    * ``1 <= start_line <= end_line <= line_count``.
    * ``len(text) <= max_chunk_chars`` and ``end_line - start_line + 1 <= max_chunk_lines``.
    * Output is deterministic and in file order. An empty file gives no chunks.
    * Every line that is not whitespace-only is covered by at least one chunk. Blank-only
      regions are *not* guaranteed to be covered: a chunk whose text is whitespace only is
      dropped (for example a file of blank lines gives no chunks).

Single over-long line: a line longer than ``max_chunk_chars`` cannot fit in a chunk. It is cut
into consecutive pieces of at most ``max_chunk_chars`` characters. Each piece is a chunk with
``start_line == end_line`` and a ``part`` number (1, 2, ...). The pieces are substrings of the
line (terminator included in the last piece), so joining the pieces gives the line back. This
is the only case where ``text`` is not the full line.

``part``: when a block or file is split into several windows or pieces, the pieces are
numbered ``part=1..n``. A block that fits in one chunk has ``part=None``.

Windows overlap by ``window_overlap_lines`` lines (the overlap is dropped next to a over-long
line, and a window always advances by at least one line).

``is_test`` rule (``is_test_path``): the path has a ``src/test/`` segment (at the start or after
a ``/``), or the base name ends with ``Test.java`` or ``Tests.java``. It is set on every chunk of
such a file, whatever the file kind.

``chunk_kind`` values produced here: ``build`` (POM, Gradle), ``container`` (Dockerfile),
``config`` (YAML, properties, workflows), ``fallback``, and for Java ``method`` (method or
constructor), ``test`` (test method), ``class`` and ``header`` (see ``JavaChunker``).
``chunk_id`` and the embedding text belong to task 9.7.

Scanners are line based and tolerant. They never fail on malformed input; at worst a block is
larger than expected and gets split by line windows.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, Protocol

from buildsage.code_rag.filtering import IncludedFile

if TYPE_CHECKING:
    from buildsage.code_rag.structure.java import JavaElement

ChunkKind = Literal["class", "method", "test", "header", "config", "build", "container", "fallback"]

_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+")

DEFAULT_MAX_CHUNK_LINES = 80
DEFAULT_MAX_CHUNK_CHARS = 4000
DEFAULT_WINDOW_OVERLAP_LINES = 5


class StructureParseError(Exception):
    """A structural chunker could not parse a file. The registry falls back to line windows."""


@dataclass(frozen=True, slots=True)
class ChunkerConfig:
    """Size limits for chunking. These are code-RAG tuning values, not shared settings.

    Attributes:
        max_chunk_lines: Maximum number of lines in a chunk.
        max_chunk_chars: Maximum number of characters in a chunk (terminators count).
        window_overlap_lines: Lines shared by consecutive windows when a range is split.
            Must be smaller than ``max_chunk_lines``.
    """

    max_chunk_lines: int = DEFAULT_MAX_CHUNK_LINES
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    window_overlap_lines: int = DEFAULT_WINDOW_OVERLAP_LINES

    def __post_init__(self) -> None:
        if self.max_chunk_lines < 1:
            raise ValueError("max_chunk_lines must be positive.")
        if self.max_chunk_chars < 1:
            raise ValueError("max_chunk_chars must be positive.")
        if not 0 <= self.window_overlap_lines < self.max_chunk_lines:
            raise ValueError("window_overlap_lines must be in [0, max_chunk_lines).")


@dataclass(frozen=True, slots=True)
class CodeChunk:
    """One chunk of a source file, before metadata (task 9.7) is added.

    ``start_line`` and ``end_line`` are 1-based and inclusive. See the module docstring for
    the exact meaning of ``text`` and ``part``.
    """

    path: str
    start_line: int
    end_line: int
    text: str
    chunk_kind: ChunkKind
    file_kind: str
    class_name: str | None = None
    method_name: str | None = None
    signature: str | None = None
    is_test: bool = False
    part: int | None = None


class Chunker(Protocol):
    """Splits one decoded file into chunks."""

    def chunk(self, path: str, text: str, file_kind: str) -> list[CodeChunk]:
        """Return the chunks of ``text`` in file order."""
        ...


def decode_text(data: bytes) -> str:
    """Decode file bytes as UTF-8, replacing invalid sequences."""
    return data.decode("utf-8", errors="replace")


def split_lines(text: str) -> list[str]:
    """Split text into lines that keep their terminators (see the module docstring)."""
    return _LINE_RE.findall(text)


def is_test_path(path: str) -> bool:
    """Whether the path is a test file (``src/test/`` segment, ``*Test.java``, ``*Tests.java``)."""
    if path.startswith("src/test/") or "/src/test/" in path:
        return True
    name = path.rsplit("/", 1)[-1]
    return name.endswith(("Test.java", "Tests.java"))


# --- Shared splitting machinery ---------------------------------------------------------------

_Range = tuple[int, int]  # 0-based inclusive line indexes


@dataclass(frozen=True, slots=True)
class _Segment:
    start: int
    end: int
    lo: int | None = None  # character slice, only for pieces of an over-long line
    hi: int | None = None


def _split_range(lines: list[str], start: int, end: int, config: ChunkerConfig) -> list[_Segment]:
    """Cut the range into bounded windows with overlap, and cut over-long lines."""
    max_chars = config.max_chunk_chars
    max_lines = config.max_chunk_lines
    segments: list[_Segment] = []
    i = start
    while i <= end:
        if len(lines[i]) > max_chars:
            size = len(lines[i])
            for lo in range(0, size, max_chars):
                segments.append(_Segment(i, i, lo, min(lo + max_chars, size)))
            i += 1
            continue
        j = i
        chars = len(lines[i])
        while (
            j + 1 <= end
            and j + 1 - i + 1 <= max_lines
            and len(lines[j + 1]) <= max_chars
            and chars + len(lines[j + 1]) <= max_chars
        ):
            j += 1
            chars += len(lines[j])
        segments.append(_Segment(i, j))
        if j >= end:
            break
        if len(lines[j + 1]) > max_chars:
            i = j + 1
        else:
            i = max(j + 1 - config.window_overlap_lines, i + 1)
    return segments


def _fits(lines: list[str], start: int, end: int, config: ChunkerConfig) -> bool:
    if end - start + 1 > config.max_chunk_lines:
        return False
    return sum(len(line) for line in lines[start : end + 1]) <= config.max_chunk_chars


def _emit(
    path: str,
    lines: list[str],
    ranges: list[_Range],
    chunk_kind: ChunkKind,
    file_kind: str,
    config: ChunkerConfig,
) -> list[CodeChunk]:
    """Turn ranges into chunks, splitting ranges over the limits and dropping blank chunks."""
    is_test = is_test_path(path)
    chunks: list[CodeChunk] = []
    for start, end in ranges:
        if _fits(lines, start, end, config):
            segments = [_Segment(start, end)]
            numbered = False
        else:
            segments = _split_range(lines, start, end, config)
            numbered = len(segments) > 1
        for number, seg in enumerate(segments, start=1):
            if seg.lo is not None and seg.hi is not None:
                text = lines[seg.start][seg.lo : seg.hi]
            else:
                text = "".join(lines[seg.start : seg.end + 1])
            if not text.strip():
                continue
            chunks.append(
                CodeChunk(
                    path=path,
                    start_line=seg.start + 1,
                    end_line=seg.end + 1,
                    text=text,
                    chunk_kind=chunk_kind,
                    file_kind=file_kind,
                    is_test=is_test,
                    part=number if numbered else None,
                )
            )
    return chunks


def _fill(count: int, blocks: list[_Range]) -> list[_Range]:
    """Complete sorted blocks to a partition of ``0..count-1`` by adding the gaps."""
    ranges: list[_Range] = []
    pos = 0
    for start, end in sorted(blocks):
        start = max(start, pos)
        if start > end:
            continue
        if start > pos:
            ranges.append((pos, start - 1))
        ranges.append((start, end))
        pos = end + 1
    if pos < count:
        ranges.append((pos, count - 1))
    return ranges


def _ranges_from_starts(count: int, starts: list[int]) -> list[_Range]:
    """Partition ``0..count-1`` into ranges that begin at the given indexes (0 is implied)."""
    points = sorted({0, *(s for s in starts if 0 <= s < count)})
    return [
        (point, (points[k + 1] - 1) if k + 1 < len(points) else count - 1)
        for k, point in enumerate(points)
    ]


def _with_leading_comments(lines: list[str], index: int) -> int:
    """Move a block start up over the unindented ``#`` comment lines directly above it."""
    while index > 0 and lines[index - 1].startswith("#"):
        index -= 1
    return index


def _chunk_kind_for(file_kind: str) -> ChunkKind:
    if file_kind == "build":
        return "build"
    if file_kind == "container":
        return "container"
    return "config"


# --- Fallback chunker -------------------------------------------------------------------------


class FallbackChunker:
    """Bounded line windows over the whole file, ``chunk_kind="fallback"``."""

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._config = config if config is not None else ChunkerConfig()

    def chunk(self, path: str, text: str, file_kind: str) -> list[CodeChunk]:
        lines = split_lines(text)
        if not lines:
            return []
        return _emit(path, lines, [(0, len(lines) - 1)], "fallback", file_kind, self._config)


# --- Block chunkers ---------------------------------------------------------------------------


class _BlockChunker:
    """Base class: subclasses find a partition of the file into logical blocks."""

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._config = config if config is not None else ChunkerConfig()

    def chunk(self, path: str, text: str, file_kind: str) -> list[CodeChunk]:
        lines = split_lines(text)
        if not lines:
            return []
        ranges: list[_Range] = []
        for start, end in self._blocks(lines):
            ranges.extend(self._refine(lines, start, end))
        return _emit(path, lines, ranges, _chunk_kind_for(file_kind), file_kind, self._config)

    def _blocks(self, lines: list[str]) -> list[_Range]:
        raise NotImplementedError

    def _refine(self, lines: list[str], start: int, end: int) -> list[_Range]:
        """Split a block that is over the limits along its own structure. Default: no split."""
        return [(start, end)]


_POM_TARGETS = frozenset({"dependencies", "build", "properties", "dependencyManagement"})
_XML_TOKEN = re.compile(
    r"<!--.*?-->|<\?.*?\?>|<!\[CDATA\[.*?\]\]>|<![^>]*>"
    r"|<(/?)([A-Za-z_][^\s/>]*)(?:\"[^\"]*\"|'[^']*'|[^>\"'])*?(/?)>",
    re.DOTALL,
)


class PomChunker(_BlockChunker):
    """``pom.xml``: one chunk per top-level ``dependencies``, ``build``, ``properties`` and
    ``dependencyManagement`` element. The rest of the file (header, parent, coordinates, closing
    tag) forms the remaining chunks. Uses a tag scanner on the text, not an XML parser."""

    def _blocks(self, lines: list[str]) -> list[_Range]:
        text = "".join(lines)
        offsets: list[int] = []
        total = 0
        for line in lines:
            offsets.append(total)
            total += len(line)

        def line_of(position: int) -> int:
            return bisect_right(offsets, position) - 1

        depth = 0
        open_block: tuple[int, str] | None = None
        blocks: list[_Range] = []
        for match in _XML_TOKEN.finditer(text):
            name = match.group(2)
            if name is None:
                continue
            first = line_of(match.start())
            last = line_of(match.end() - 1)
            if match.group(1) == "/":
                depth = max(depth - 1, 0)
                if open_block is not None and depth == 1 and name == open_block[1]:
                    blocks.append((open_block[0], last))
                    open_block = None
                continue
            self_closing = match.group(3) == "/"
            if depth == 1 and open_block is None and name in _POM_TARGETS:
                if self_closing:
                    blocks.append((first, last))
                else:
                    open_block = (first, name)
            if not self_closing:
                depth += 1
        if open_block is not None:
            blocks.append((open_block[0], len(lines) - 1))
        return _fill(len(lines), blocks)


_GRADLE_TARGET = re.compile(r"^(dependencies|plugins|repositories)\s*\{")
_STRING_RE = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'")


def _gradle_clean(line: str, in_comment: bool) -> tuple[str, bool]:
    """Remove strings and comments from a line so braces can be counted."""
    out = ""
    rest = line
    while rest:
        if in_comment:
            close = rest.find("*/")
            if close < 0:
                return out, True
            rest = rest[close + 2 :]
            in_comment = False
            continue
        rest_no_str = _STRING_RE.sub('""', rest)
        open_at = rest_no_str.find("/*")
        line_at = rest_no_str.find("//")
        if line_at >= 0 and (open_at < 0 or line_at < open_at):
            return out + rest_no_str[:line_at], False
        if open_at >= 0:
            out += rest_no_str[:open_at]
            rest = rest_no_str[open_at + 2 :]
            in_comment = True
            continue
        return out + rest_no_str, False
    return out, in_comment


class GradleChunker(_BlockChunker):
    """Gradle files: top-level ``dependencies { }``, ``plugins { }`` and ``repositories { }``
    blocks, found by counting braces per line. The rest forms the remaining chunks."""

    def _blocks(self, lines: list[str]) -> list[_Range]:
        depth = 0
        in_comment = False
        block_start: int | None = None
        blocks: list[_Range] = []
        for index, line in enumerate(lines):
            cleaned, in_comment = _gradle_clean(line, in_comment)
            if depth == 0 and block_start is None and _GRADLE_TARGET.match(cleaned):
                block_start = index
            depth = max(depth + cleaned.count("{") - cleaned.count("}"), 0)
            if block_start is not None and depth == 0:
                blocks.append((block_start, index))
                block_start = None
        if block_start is not None:
            blocks.append((block_start, len(lines) - 1))
        return _fill(len(lines), blocks)


_DOCKER_FROM = re.compile(r"^\s*FROM(\s|$)", re.IGNORECASE)


class DockerfileChunker(_BlockChunker):
    """Dockerfile: one chunk per build stage (each ``FROM`` starts a stage, with the comment
    lines directly above it). Instructions before the first ``FROM`` form a header chunk.
    Continuation lines (``\\``) stay with their instruction. An over-limit stage is split by
    line windows, which can cut between continuation lines."""

    def _blocks(self, lines: list[str]) -> list[_Range]:
        starts: list[int] = []
        continued = False
        for index, line in enumerate(lines):
            stripped = line.strip()
            if continued:
                if stripped and not stripped.startswith("#"):
                    continued = stripped.endswith("\\")
                continue
            if not stripped or stripped.startswith("#"):
                continue
            if _DOCKER_FROM.match(line):
                starts.append(_with_leading_comments(lines, index))
            continued = stripped.endswith("\\")
        return _ranges_from_starts(len(lines), starts)


class YamlChunker(_BlockChunker):
    """YAML and workflows: one chunk per top-level key (an unindented line), with the comment
    lines directly above it. A top-level block over the limits is split per second-level key
    (for example each job under ``jobs:``); the first second-level key stays with the top-level
    key line. A top-level sequence stays with the key above it."""

    def _blocks(self, lines: list[str]) -> list[_Range]:
        starts = [
            _with_leading_comments(lines, index)
            for index, line in enumerate(lines)
            if line[:1] not in ("", " ", "\t", "#", "\r", "\n", "-") or line.startswith("---")
        ]
        return _ranges_from_starts(len(lines), starts)

    def _refine(self, lines: list[str], start: int, end: int) -> list[_Range]:
        if _fits(lines, start, end, self._config):
            return [(start, end)]
        key = start
        while key <= end and lines[key].startswith("#"):
            key += 1
        body = [
            i
            for i in range(key + 1, end + 1)
            if lines[i].strip() and not lines[i].lstrip().startswith("#")
        ]
        if not body:
            return [(start, end)]
        indent = min(len(lines[i]) - len(lines[i].lstrip()) for i in body)
        child_starts: list[int] = []
        for i in body:
            if len(lines[i]) - len(lines[i].lstrip()) != indent:
                continue
            j = i
            while j - 1 > key and lines[j - 1].strip().startswith("#") and j - 1 not in body:
                j -= 1
            child_starts.append(j)
        if len(child_starts) < 2:
            return [(start, end)]
        bounds = [start, *child_starts[1:]]
        return [
            (bound, (bounds[k + 1] - 1) if k + 1 < len(bounds) else end)
            for k, bound in enumerate(bounds)
        ]


class PropertiesChunker(_BlockChunker):
    """``.properties`` and ``.env.example``: contiguous groups of key lines. Blank lines and
    comment lines (``#`` or ``!``) separate groups. A comment run directly above a group joins
    that group; other comment runs form their own chunk. Lines that continue a value with a
    trailing ``\\`` stay in the group."""

    def _blocks(self, lines: list[str]) -> list[_Range]:
        kinds: list[str] = []
        continued = False
        for line in lines:
            stripped = line.strip()
            if continued:
                kinds.append("K")
                continued = stripped.endswith("\\")
            elif not stripped:
                kinds.append("B")
            elif stripped[0] in "#!":
                kinds.append("C")
            else:
                kinds.append("K")
                continued = stripped.endswith("\\")
        starts: list[int] = []
        for i in range(1, len(lines)):
            prev = kinds[i - 1]
            if (kinds[i] == "C" and prev != "C") or (kinds[i] == "K" and prev == "B"):
                starts.append(i)
        return _ranges_from_starts(len(lines), starts)


# --- Structural Java chunker ------------------------------------------------------------------


class JavaChunker:
    """Structural chunks for Java files, from ``extract_java_structure``.

    The file is partitioned into disjoint line ranges, so ``text`` always equals the file lines
    of the range and every non-blank line is covered:

    * One chunk per method and constructor (``chunk_kind="method"``, or ``"test"`` for a test
      method). The range starts at the Javadoc, if any, else at the first annotation or modifier
      line, and ends at the closing brace. ``class_name`` is the qualified enclosing type
      (``Outer.Inner``), ``method_name`` the member name, ``signature`` its signature.
    * The remaining lines are class-summary chunks (``chunk_kind="class"``): from a type's
      header (with its Javadoc and annotations) up to the next member or nested type. That holds
      the declaration and the fields written before the first method. The chunk has the type's
      ``class_name`` and ``signature``. Later lines (fields after methods, closing braces) form
      further ``class`` chunks of the innermost enclosing type, without ``signature``.
    * Lines outside any type (package, imports) are ``header`` chunks.
    * A range over the size limits is split into line windows with ``part`` numbers. Every part
      keeps ``class_name``, ``method_name`` and ``signature``, so the signature header is in the
      embedding text of each part (task 9.7) while ``text`` stays an exact slice of the file.
    * Members that share a line with another member are merged into the first one's chunk.

    ``is_test`` is set for test paths, test classes and test methods. Syntax errors raise
    ``JavaStructureError`` (a ``StructureParseError``), so the registry falls back to windows.
    """

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._config = config if config is not None else ChunkerConfig()

    def chunk(self, path: str, text: str, file_kind: str) -> list[CodeChunk]:
        from buildsage.code_rag.structure.java import extract_java_structure

        lines = split_lines(text)
        if not lines:
            return []
        structure = extract_java_structure(text, path)
        count = len(lines)

        def begin(element: JavaElement) -> int:
            first = element.doc_start_line or element.start_line
            return min(first, element.start_line) - 1

        types = [e for e in structure.elements if e.kind not in ("method", "constructor", "field")]
        members = sorted(
            (e for e in structure.elements if e.kind in ("method", "constructor")),
            key=lambda e: (begin(e), e.end_line),
        )
        merged: list[tuple[int, int, JavaElement]] = []
        for member in members:
            start, end = begin(member), min(member.end_line, count) - 1
            if merged and start <= merged[-1][1]:
                first = merged[-1]
                merged[-1] = (first[0], max(first[1], end), first[2])
            elif start <= end:
                merged.append((start, end, member))
        by_range = {(start, end): member for start, end, member in merged}
        type_starts = {begin(t) for t in types}

        def enclosing(index: int) -> JavaElement | None:
            line = index + 1
            best: JavaElement | None = None
            for t in types:
                inside = begin(t) + 1 <= line <= t.end_line
                if inside and (best is None or begin(t) >= begin(best)):
                    best = t
            return best

        pieces: list[CodeChunk] = []
        for start, end in _fill(count, [(s, e) for s, e, _ in merged]):
            owner_member = by_range.get((start, end))
            if owner_member is not None:
                kind: ChunkKind = "test" if owner_member.is_test else "method"
                parts = _emit(path, lines, [(start, end)], kind, file_kind, self._config)
                pieces.extend(
                    replace(
                        c,
                        class_name=owner_member.parent,
                        method_name=owner_member.name,
                        signature=owner_member.signature,
                        is_test=c.is_test or owner_member.is_test,
                    )
                    for c in parts
                )
                continue
            cuts = [start, *sorted(t for t in type_starts if start < t <= end), end + 1]
            for lo, hi in pairwise(cuts):
                owner = enclosing(lo)
                parts = _emit(
                    path,
                    lines,
                    [(lo, hi - 1)],
                    "class" if owner else "header",
                    file_kind,
                    self._config,
                )
                if owner is None:
                    pieces.extend(parts)
                    continue
                is_summary = begin(owner) == lo
                pieces.extend(
                    replace(
                        c,
                        class_name=owner.qualified_name,
                        signature=owner.signature if is_summary else None,
                        is_test=c.is_test or owner.is_test,
                    )
                    for c in parts
                )
        return pieces


# --- Registry ---------------------------------------------------------------------------------


class ChunkerRegistry:
    """Chooses a chunker by base file name first, then by ``file_kind``, then the fallback.

    Name patterns are tried in registration order (``fnmatch``, case-sensitive). Registering
    a chunker for a ``file_kind`` replaces the previous one for that kind.
    """

    def __init__(self, fallback: Chunker) -> None:
        self._fallback = fallback
        self._by_name: list[tuple[str, Chunker]] = []
        self._by_kind: dict[str, Chunker] = {}

    @property
    def fallback(self) -> Chunker:
        """The chunker used when nothing else matches or a structural chunker fails."""
        return self._fallback

    def register(
        self,
        chunker: Chunker,
        *,
        file_kind: str | None = None,
        name_pattern: str | None = None,
    ) -> None:
        """Register a chunker for a file kind, a base name pattern, or both."""
        if file_kind is None and name_pattern is None:
            raise ValueError("Give file_kind or name_pattern.")
        if name_pattern is not None:
            self._by_name.append((name_pattern, chunker))
        if file_kind is not None:
            self._by_kind[file_kind] = chunker

    def select(self, path: str, file_kind: str) -> Chunker:
        """The chunker for this file."""
        name = path.rsplit("/", 1)[-1]
        for pattern, chunker in self._by_name:
            if fnmatchcase(name, pattern):
                return chunker
        return self._by_kind.get(file_kind, self._fallback)

    def chunk(self, path: str, text: str, file_kind: str) -> list[CodeChunk]:
        """Chunk a file. A ``StructureParseError`` switches to the fallback chunker."""
        chunker = self.select(path, file_kind)
        try:
            return chunker.chunk(path, text, file_kind)
        except StructureParseError:
            return self._fallback.chunk(path, text, file_kind)


_DEFAULT_NAME_RULES: tuple[tuple[tuple[str, ...], Callable[[ChunkerConfig], Chunker]], ...] = (
    (("pom.xml",), PomChunker),
    (("*.gradle", "*.gradle.kts"), GradleChunker),
    (("Dockerfile", "Dockerfile.*", "*.dockerfile"), DockerfileChunker),
    (("*.yml", "*.yaml"), YamlChunker),
    (("*.properties", ".env.example"), PropertiesChunker),
)


def default_registry(config: ChunkerConfig | None = None) -> ChunkerRegistry:
    """Registry with the structural Java chunker, the block chunkers and the fallback chunker.

    ``.java`` files (file kind ``java``) use ``JavaChunker``. Files with no matching rule, such
    as ``.dockerignore``, and Java files with syntax errors use the fallback chunker.
    """
    cfg = config if config is not None else ChunkerConfig()
    registry = ChunkerRegistry(FallbackChunker(cfg))
    registry.register(JavaChunker(cfg), file_kind="java")
    for patterns, factory in _DEFAULT_NAME_RULES:
        chunker = factory(cfg)
        for pattern in patterns:
            registry.register(chunker, name_pattern=pattern)
    return registry


def chunk_text(
    path: str,
    text: str,
    file_kind: str,
    registry: ChunkerRegistry | None = None,
) -> list[CodeChunk]:
    """Chunk decoded text with the given registry (default: ``default_registry()``)."""
    return (registry if registry is not None else default_registry()).chunk(path, text, file_kind)


def chunk_file(file: IncludedFile, registry: ChunkerRegistry | None = None) -> list[CodeChunk]:
    """Decode an included file and chunk it."""
    return chunk_text(file.path, decode_text(file.content), file.file_kind, registry)
