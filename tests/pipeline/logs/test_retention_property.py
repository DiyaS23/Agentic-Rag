"""Property test for the error segmenter: error-line retention and stack-trace contiguity."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from hypothesis import given
from hypothesis import strategies as st

from buildsage.pipeline.logs.normalize import NormalizedLine
from buildsage.pipeline.logs.patterns import match_line
from buildsage.pipeline.logs.segmenter import SegmenterConfig, segment_lines

_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=10)
_CLASS = st.builds(lambda w: w.capitalize(), _WORD)

_NOISE = st.one_of(
    st.builds(lambda w: f"[INFO] Downloading {w}-1.0.jar", _WORD),
    st.builds(lambda n: f"[INFO] Tests run: {n}, Failures: 0, Errors: 0", st.integers(0, 99)),
    st.builds(lambda a, w: f"Step {a}/9 : RUN make {w}", st.integers(1, 9), _WORD),
    st.builds(lambda a, b: " ".join([a, b]), _WORD, _WORD),
    st.just(""),
).filter(lambda text: not match_line(text))

_ERROR_LINES = (
    "[ERROR] Failed to compile module app",
    "[ERROR] COMPILATION ERROR :",
    "src/Main.java:12: error: cannot find symbol",
    "ERROR [build 3/5] RUN npm install",
    "Could not resolve placeholder 'DB_URL' in value \"${DB_URL}\"",
)

_EXCEPTIONS = (
    "java.lang.IllegalStateException: boom",
    "org.example.CustomException: bad state",
    "java.lang.NullPointerException",
)


@st.composite
def _trace(draw: st.DrawFn) -> list[str]:
    def frames(n: int) -> list[str]:
        return [
            f"\tat com.example.{draw(_CLASS)}.run({draw(_CLASS)}.java:{draw(st.integers(1, 999))})"
            for _ in range(n)
        ]

    lines = [draw(st.sampled_from(_EXCEPTIONS)), *frames(draw(st.integers(1, 8)))]
    if draw(st.booleans()):
        lines.append("Caused by: java.io.IOException: disk full")
        lines.extend(frames(draw(st.integers(1, 5))))
        lines.append(f"\t... {draw(st.integers(1, 30))} more")
    return lines


# A block is noise (kind "noise"), a single error line ("error") or a whole trace ("trace").
_BLOCK = st.one_of(
    _NOISE.map(lambda t: ("noise", [t])),
    st.sampled_from(_ERROR_LINES).map(lambda t: ("error", [t])),
    _trace().map(lambda lines: ("trace", lines)),
)


@dataclass
class _Built:
    lines: list[NormalizedLine]
    error_numbers: list[int]
    trace_ranges: list[tuple[int, int]]


def _build(blocks: list[tuple[str, list[str]]]) -> _Built:
    built = _Built([], [], [])
    for kind, texts in blocks:
        first = len(built.lines) + 1
        built.lines.extend(
            NormalizedLine(original_line=first + i, text=text) for i, text in enumerate(texts)
        )
        last = len(built.lines)
        if kind == "error":
            built.error_numbers.append(first)
        elif kind == "trace":
            built.trace_ranges.append((first, last))
    return built


@given(blocks=st.lists(_BLOCK, min_size=1, max_size=60))
def test_error_lines_retained_and_traces_contiguous(blocks: list[tuple[str, list[str]]]) -> None:
    """Feature: buildsage-requirements, Property 7: Error-line retention and stack-trace contiguity.

    **Validates: Requirements 4.2, 4.4, 4.5**
    """
    built = _build(blocks)
    result = segment_lines(built.lines, SegmenterConfig(max_segments=10_000))
    assert not result.truncated
    segments = result.segments

    # Segments are sorted by start line and do not overlap.
    for seg in segments:
        assert seg.start_line <= seg.end_line
    for prev, nxt in pairwise(segments):
        assert prev.end_line < nxt.start_line

    for number in built.error_numbers:
        assert any(s.start_line <= number <= s.end_line for s in segments), number

    for first, last in built.trace_ranges:
        assert any(s.start_line <= first and last <= s.end_line for s in segments), (first, last)
