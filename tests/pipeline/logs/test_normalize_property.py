"""Property test for log normalization.

Feature: buildsage-requirements, Property 5: Normalization idempotence and determinism

**Validates: Requirements 4.1, 4.6**
"""

from __future__ import annotations

import itertools
import re

from hypothesis import given
from hypothesis import strategies as st

from buildsage.pipeline.logs.normalize import iter_normalized_lines, normalize_log

# Independent oracle regex (not imported from the normalizer).
_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z ")

_ANSI_PIECES = st.sampled_from(
    [
        "\x1b[0m",
        "\x1b[31;1m",
        "\x1b[38;5;196m",
        "\x1b[0K",
        "\x1b[2J",
        "\x1b]0;title\x07",
        "\x1b]8;;http://example.com\x1b\\",
    ]
)
_TERMINATORS = st.sampled_from(["\n", "\r\n", "\r"])
_TIMESTAMPS = st.builds(
    lambda y, mo, d, h, mi, s, f: f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}.{f:07d}Z ",
    st.integers(0, 9999),
    st.integers(1, 12),
    st.integers(1, 28),
    st.integers(0, 23),
    st.integers(0, 59),
    st.integers(0, 59),
    st.integers(0, 9_999_999),
)
_TEXT = st.text(
    alphabet=st.characters(blacklist_characters="\x1b\r\n", blacklist_categories=("Cs",)),
    max_size=40,
)


@st.composite
def _line(draw: st.DrawFn) -> str:
    parts = draw(st.lists(st.one_of(_TEXT, _ANSI_PIECES), max_size=5))
    line = "".join(parts)
    if draw(st.booleans()):
        line = draw(_TIMESTAMPS) + line
    if draw(st.booleans()):
        line = draw(_ANSI_PIECES) + line
    return line


@st.composite
def _structured_log(draw: st.DrawFn) -> bytes:
    lines = draw(st.lists(_line(), max_size=8))
    out = ""
    for line in lines:
        out += line + draw(_TERMINATORS)
    if lines and draw(st.booleans()):
        out = out.rstrip("\r\n")
    data = out.encode("utf-8")
    if draw(st.booleans()):
        bad = draw(st.lists(st.sampled_from([b"\xff", b"\xc3", b"\x80", b"\xe2\x82"]), max_size=3))
        for piece in bad:
            at = draw(st.integers(0, len(data)))
            data = data[:at] + piece + data[at:]
    return data


_RAW = st.one_of(_structured_log(), st.binary(max_size=200))


def _chunk(data: bytes, cuts: list[int]) -> list[bytes]:
    points = sorted({c % (len(data) + 1) for c in cuts} | {0, len(data)})
    return [data[a:b] for a, b in itertools.pairwise(points)]


def _reencode(texts: list[str]) -> bytes:
    return "".join(t + "\n" for t in texts).encode("utf-8")


@given(raw=_RAW)
def test_normalized_output_is_clean(raw: bytes) -> None:
    result = normalize_log(raw)
    for line in result.lines:
        assert "\x1b" not in line.text
        assert "\r" not in line.text
        assert "\n" not in line.text
        assert _PREFIX.search(line.text) is None


@given(raw=_RAW)
def test_normalization_is_idempotent(raw: bytes) -> None:
    first = [x.text for x in normalize_log(raw).lines]
    second = [x.text for x in normalize_log(_reencode(first)).lines]
    assert second == first


@given(raw=_RAW)
def test_normalization_is_deterministic(raw: bytes) -> None:
    assert normalize_log(raw) == normalize_log(raw)


@given(raw=_RAW, cuts=st.lists(st.integers(0, 10_000), max_size=6))
def test_chunking_does_not_change_result(raw: bytes, cuts: list[int]) -> None:
    whole = normalize_log(raw)
    chunked = tuple(iter_normalized_lines(_chunk(raw, cuts)))
    assert chunked == whole.lines


@given(raw=_RAW)
def test_line_index_is_one_based_and_strictly_increasing(raw: bytes) -> None:
    result = normalize_log(raw)
    index = result.line_index
    assert len(index) == len(result.lines)
    assert all(a < b for a, b in itertools.pairwise(index))
    assert all(i >= 1 for i in index)
    assert index == tuple(x.original_line for x in result.lines)
