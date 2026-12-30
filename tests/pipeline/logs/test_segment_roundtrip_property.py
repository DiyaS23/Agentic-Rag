"""Property test for log segment references.

Feature: buildsage-requirements, Property 6: Log segment reference round trip

For any raw log and any segment extracted from it, reading the original lines of the raw log at the
segment's line range and applying the same normalization and redaction gives exactly the segment
text.

**Validates: Requirements 4.3, 4.10**
"""

from __future__ import annotations

import re

from hypothesis import given
from hypothesis import strategies as st

from buildsage.common.redaction import Redactor
from buildsage.pipeline.logs.normalize import normalize_line
from buildsage.pipeline.logs.processor import MAX_SEGMENT_CHARS, LogProcessor

CONFIGURED_SECRET = "cfg-" + "s3cr3t" + "-value-" + "Z" * 8
_GITHUB_TOKEN = "ghp_" + "A" * 36
_REDACTOR = Redactor([CONFIGURED_SECRET])
_PROCESSOR = LogProcessor(_REDACTOR)

_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=10)
_SECRET = st.sampled_from([_GITHUB_TOKEN, CONFIGURED_SECRET, "Bearer " + "x" * 30])
_NOISE = st.one_of(
    st.builds(lambda w: f"[INFO] Downloading {w}-1.0.jar", _WORD),
    st.builds(lambda a, b: f"{a} {b}", _WORD, _WORD),
    st.builds(lambda w, s: f"export {w.upper()}_KEY={s}", _WORD, _SECRET),
    st.just(""),
    st.just("   "),
)
_ERROR = st.one_of(
    st.builds(lambda w: f"[ERROR] Failed to compile module {w}", _WORD),
    st.builds(lambda w: f"src/{w}.java:12: error: cannot find symbol", _WORD),
    st.builds(lambda w, s: f"[ERROR] auth failed for {w} using {s}", _WORD, _SECRET),
    st.just("[ERROR] COMPILATION ERROR :"),
)
_TRACE = st.builds(
    lambda w, frames, cause: (
        [f"java.lang.IllegalStateException: {w}"]
        + [f"\tat com.example.{w}.run({w}.java:{n})" for n in frames]
        + ([f"Caused by: java.io.IOException: {w}"] if cause else [])
    ),
    _WORD,
    st.lists(st.integers(1, 99), min_size=1, max_size=4),
    st.booleans(),
)
_BLOCK = st.one_of(
    _NOISE.map(lambda line: [line]),
    _ERROR.map(lambda line: [line]),
    _TRACE,
)
_EOL = st.sampled_from(["\n", "\r\n", "\r"])


@st.composite
def _raw_logs(draw: st.DrawFn) -> bytes:
    blocks = draw(st.lists(_BLOCK, min_size=0, max_size=25))
    lines = [line for block in blocks for line in block]
    lines.insert(draw(st.integers(0, len(lines))), draw(_ERROR))  # at least one segment
    out = bytearray()
    for index, line in enumerate(lines):
        if draw(st.booleans()):
            line = "2024-03-05T10:11:12.123Z " + line
        if draw(st.integers(0, 4)) == 0:
            line = f"\x1b[31;1m{line}\x1b[0m"
        out += line.encode()
        if draw(st.integers(0, 9)) == 0:
            out += draw(st.sampled_from([b"\xff", b"\xfe\xc3", b"\x80"]))
        if index < len(lines) - 1 or draw(st.booleans()):
            out += draw(_EOL).encode()
    return bytes(out)


def _original_lines(raw: bytes) -> list[str]:
    """Split raw bytes into original lines, independently of the processor."""
    text = raw.decode("utf-8", errors="replace")
    parts = re.split(r"\r\n|\r|\n", text)
    if parts and parts[-1] == "":
        parts.pop()  # a trailing terminator does not start another line
    return parts


@given(_raw_logs())
def test_segment_reference_round_trip(raw: bytes) -> None:
    """Feature: buildsage-requirements, Property 6: Log segment reference round trip."""
    result = _PROCESSOR.process(raw, run_id=1, job_id=2)
    processed = result.processed
    originals = _original_lines(raw)

    assert not result.text_truncated
    assert len(result.evidence) == len(processed.segments)
    line_index = set(processed.line_index)
    assert processed.line_count == len(originals)

    for segment, evidence in zip(processed.segments, result.evidence, strict=True):
        assert segment.start_line in line_index
        assert segment.end_line in line_index
        assert len(segment.text) <= MAX_SEGMENT_CHARS
        window = originals[segment.start_line - 1 : segment.end_line]
        expected = _REDACTOR.redact_text("\n".join(normalize_line(line) for line in window))
        assert segment.text == expected
        assert evidence.content == segment.text
        assert evidence.evidence_id == segment.segment_id
