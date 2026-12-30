"""Streaming log normalization (design: Log Preprocessing Module, FR-04).

Normalization turns raw GitHub Actions log bytes into clean text lines:

* CRLF and lone CR line endings become LF (lines are split on ``\\r\\n``, ``\\r`` and ``\\n``).
* ANSI escape sequences (CSI, OSC, string-type and short escapes) are removed.
* A stray ESC (``\\x1b``) that does not start a recognised sequence, such as a lone ESC at the end
  of a line or an ESC followed by U+FFFD or another character outside the escape ranges, is
  removed on its own. Only the ESC is dropped; the text after it is kept, because those
  characters were not a valid escape sequence. The output therefore never contains ``\\x1b``.
  The single-character C1 CSI introducer (U+009B) is not treated as an escape and is kept.
* Leading UTF-8 byte order marks (U+FEFF) are removed from the start of a line, before the
  timestamp and group-marker rules apply (GitHub logs often start with one). This is done in
  ``normalize_line`` so the per-line function, the stream and ``normalize_log`` agree.
* The GitHub per-line timestamp prefix ``YYYY-MM-DDTHH:MM:SS(.fraction)?Z `` is removed, but only
  at the start of a line.
* Bytes are decoded as UTF-8 with replacement characters.

Empty lines are **kept**: every original line yields exactly one normalized line, so the mapping is
1:1 today. Callers must still use the returned mapping (``original_line`` / ``line_index``) and
never assume that normalized line ``i`` is original line ``i``. A final line without a trailing
newline is kept; a trailing newline does not create an extra empty line. Empty input has no lines.

Normalization is idempotent: ``normalize_line`` is applied until no further change occurs, so
removing one sequence can never expose another one. Memory is bounded by the chunk size plus the
longest single line. This module does not enforce ``max_log_bytes``; callers bound the input.
"""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

__all__ = [
    "NormalizedLine",
    "NormalizedLog",
    "iter_normalized_lines",
    "normalize_line",
    "normalize_log",
]

_ANSI_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"  # CSI: colours, erase line, cursor moves
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\|$)"  # OSC, ended by BEL, ST or end of line
    r"|\x1b[PX^_][^\x1b]*(?:\x1b\\|$)"  # DCS, SOS, PM, APC
    r"|\x1b[ -/]*[0-~]"  # two-character and nF escapes
    r"|\x1b"  # stray ESC that starts no recognised sequence (must stay last)
)
_TIMESTAMP_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z ")
_TERMINATOR_RE = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True, slots=True)
class NormalizedLine:
    """One normalized line and the 1-based number of the raw-log line it came from."""

    original_line: int
    text: str


@dataclass(frozen=True, slots=True)
class NormalizedLog:
    """Normalized lines plus the ``ProcessedLog.line_index`` mapping.

    ``line_index[i]`` is the original line number of normalized line ``i + 1``.
    """

    lines: tuple[NormalizedLine, ...]
    line_index: tuple[int, ...]


def normalize_line(text: str) -> str:
    """Normalize one line (no line terminator): strip BOMs, ANSI codes and a timestamp."""
    while True:
        new = _TIMESTAMP_RE.sub("", _ANSI_RE.sub("", text).lstrip("\ufeff"), count=1)
        if new == text:
            return text
        text = new


def _split_lines(chunks: Iterable[bytes]) -> Iterator[str]:
    """Yield decoded raw lines without terminators, handling splits across chunks."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    for chunk in chunks:
        buf += decoder.decode(chunk)
        pos = 0
        for m in _TERMINATOR_RE.finditer(buf):
            if m.group() == "\r" and m.end() == len(buf):
                break  # a following "\n" may arrive in the next chunk
            yield buf[pos : m.start()]
            pos = m.end()
        buf = buf[pos:]
    buf += decoder.decode(b"", final=True)
    pos = 0
    for m in _TERMINATOR_RE.finditer(buf):
        yield buf[pos : m.start()]
        pos = m.end()
    if pos < len(buf):
        yield buf[pos:]


def iter_normalized_lines(chunks: Iterable[bytes]) -> Iterator[NormalizedLine]:
    """Normalize chunked raw bytes line by line, with bounded memory."""
    for number, raw in enumerate(_split_lines(chunks), start=1):
        yield NormalizedLine(original_line=number, text=normalize_line(raw))


def normalize_log(raw: bytes) -> NormalizedLog:
    """Normalize a whole raw log held in memory."""
    lines = tuple(iter_normalized_lines([raw]))
    return NormalizedLog(lines=lines, line_index=tuple(x.original_line for x in lines))
