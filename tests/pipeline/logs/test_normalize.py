"""Unit tests for log normalization (task 7.1)."""

from __future__ import annotations

import pytest

from buildsage.pipeline.logs import (
    iter_normalized_lines,
    normalize_line,
    normalize_log,
)


def _texts(raw: bytes) -> list[str]:
    return [x.text for x in normalize_log(raw).lines]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"a\r\nb\r\n", ["a", "b"]),
        (b"a\rb\rc", ["a", "b", "c"]),
        (b"a\r\nb\rc\nd", ["a", "b", "c", "d"]),
        (b"a\n\nb\n", ["a", "", "b"]),
    ],
)
def test_line_endings(raw: bytes, expected: list[str]) -> None:
    assert _texts(raw) == expected


def test_empty_input_and_final_line_without_newline() -> None:
    assert normalize_log(b"").lines == ()
    assert normalize_log(b"").line_index == ()
    assert _texts(b"x\ny") == ["x", "y"]


def test_empty_lines_kept_and_mapping_explicit() -> None:
    log = normalize_log(b"a\n\nb\n")
    assert log.line_index == (1, 2, 3)
    assert [x.original_line for x in log.lines] == [1, 2, 3]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("\x1b[31mred\x1b[0m", "red"),
        ("\x1b[0Kerase", "erase"),
        ("\x1b[1;32;40mbold\x1b[m", "bold"),
        ("\x1b]0;title\x07text", "text"),
        ("\x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\", "link"),
        ("\x1b(Bplain", "plain"),
    ],
)
def test_ansi_removed(line: str, expected: str) -> None:
    assert normalize_line(line) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"\x1b\xff[0m\n", ["\ufffd[0m"]),
        (b"abc\x1b\n", ["abc"]),
        (b"abc\x1b", ["abc"]),
        ("a\x1bé b\n".encode(), ["aé b"]),
        (b"\x1b\x1b[31mred\n", ["red"]),
    ],
)
def test_stray_escape_removed(raw: bytes, expected: list[str]) -> None:
    once = _texts(raw)
    assert once == expected
    assert all("\x1b" not in t for t in once)
    assert _texts(("\n".join(once) + "\n").encode()) == once


def test_timestamp_prefix_only_at_line_start() -> None:
    assert normalize_line("2024-05-01T12:34:56.1234567Z hello") == "hello"
    assert normalize_line("2024-05-01T12:34:56Z hello") == "hello"
    mid = "at 2024-05-01T12:34:56Z hello"
    assert normalize_line(mid) == mid
    no_space = "2024-05-01T12:34:56Zhello"
    assert normalize_line(no_space) == no_space


def test_timestamp_before_ansi_and_ansi_before_timestamp() -> None:
    assert normalize_line("2024-05-01T12:34:56Z \x1b[31mboom\x1b[0m") == "boom"
    assert normalize_line("\x1b[0m2024-05-01T12:34:56Z boom") == "boom"


def test_invalid_utf8_replaced() -> None:
    assert _texts(b"ok\xff\xfe!\n") == ["ok\ufffd\ufffd!"]


def test_chunk_boundaries() -> None:
    raw = "héllo\r\nwörld ✓\rlast".encode()
    expected = _texts(raw)
    assert expected == ["héllo", "wörld ✓", "last"]
    for size in range(1, len(raw) + 1):
        chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
        assert [x.text for x in iter_normalized_lines(chunks)] == expected


def test_crlf_split_across_chunks_is_one_break() -> None:
    lines = list(iter_normalized_lines([b"a\r", b"\nb"]))
    assert [(x.original_line, x.text) for x in lines] == [(1, "a"), (2, "b")]


def test_multibyte_char_split_across_chunks() -> None:
    data = "€".encode()
    lines = list(iter_normalized_lines([b"x" + data[:1], data[1:], b"\n"]))
    assert [x.text for x in lines] == ["x€"]


def test_truncated_multibyte_at_end_replaced() -> None:
    assert _texts(b"x" + "€".encode()[:2]) == ["x\ufffd"]


@pytest.mark.parametrize(
    "raw",
    [
        b"2024-05-01T12:34:56Z \x1b[31mred\x1b[0m\r\n",
        b"2024-05-01T12:34:56Z 2024-05-01T12:34:57Z nested\n",
        b"\x1b[3\x1b[1m1mhidden-escape\n",
        b"plain\n\n\xff\n",
    ],
)
def test_idempotent(raw: bytes) -> None:
    once = _texts(raw)
    again = _texts(("\n".join(once) + "\n").encode())
    assert again == once


def test_bom_before_timestamp_is_stripped() -> None:
    assert _texts("\ufeff2024-05-01T12:34:56Z hello\n".encode()) == ["hello"]
    assert normalize_line("\ufeff\ufeff2024-05-01T12:34:56Z hello") == "hello"


def test_bom_before_group_marker_is_recognised() -> None:
    assert _texts("\ufeff##[group]Run x\n".encode()) == ["##[group]Run x"]
    assert _texts("\ufeff2024-05-01T12:34:56Z ##[group]Run x\n".encode()) == ["##[group]Run x"]


def test_bom_split_across_chunks() -> None:
    chunks = [b"\xef", b"\xbb\xbf2024-05-01T12:34:56Z ##[group]Run x\n", b"b\n"]
    lines = list(iter_normalized_lines(chunks))
    assert [x.text for x in lines] == ["##[group]Run x", "b"]
    assert [x.original_line for x in lines] == [1, 2]


def test_bom_idempotent() -> None:
    once = _texts("\ufeff2024-05-01T12:34:56Z \ufeff##[group]Run x\n".encode())
    assert _texts(("\n".join(once) + "\n").encode()) == once
