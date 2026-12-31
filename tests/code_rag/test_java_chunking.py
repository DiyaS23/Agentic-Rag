"""Unit tests for the structural Java chunker (task 9.5, requirements 6.3 and 6.4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from buildsage.code_rag.chunking import (
    ChunkerConfig,
    CodeChunk,
    chunk_text,
    default_registry,
    split_lines,
)
from buildsage.code_rag.structure import extract_java_structure

APP = Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "java_app"
SMALL = ChunkerConfig(max_chunk_lines=6, max_chunk_chars=300, window_overlap_lines=1)

SAMPLE = """package a;

import java.util.List;

/** Doc. */
@Service
public class Outer {
    private int x;

    /** Make it. */
    @Override
    public Outer(int x) {
        this.x = x;
    }

    @Test
    void checks() {
        assert true;
    }

    static class Inner {
        int y;

        int get() {
            return y;
        }
    }
}
"""


def _check_round_trip(chunks: list[CodeChunk], text: str, config: ChunkerConfig) -> None:
    lines = split_lines(text)
    for c in chunks:
        assert 1 <= c.start_line <= c.end_line <= len(lines)
        assert c.text == "".join(lines[c.start_line - 1 : c.end_line])
        assert c.end_line - c.start_line + 1 <= config.max_chunk_lines
        assert len(c.text) <= config.max_chunk_chars
    covered = {n for c in chunks for n in range(c.start_line, c.end_line + 1)}
    for number, line in enumerate(lines, start=1):
        if line.strip():
            assert number in covered


def test_sample_chunks_and_names() -> None:
    chunks = chunk_text("src/main/java/a/Outer.java", SAMPLE, "java")
    _check_round_trip(chunks, SAMPLE, ChunkerConfig())
    summary = [(c.chunk_kind, c.class_name, c.start_line, c.end_line) for c in chunks]
    assert summary == [
        ("header", None, 1, 4),
        ("class", "Outer", 5, 9),
        ("method", "Outer", 10, 14),
        ("test", "Outer", 16, 19),
        ("class", "Outer.Inner", 21, 23),
        ("method", "Outer.Inner", 24, 26),
        ("class", "Outer.Inner", 27, 28),
    ]
    summary_chunk = chunks[1]
    assert summary_chunk.signature == "public class Outer"
    assert summary_chunk.method_name is None
    ctor = chunks[2]
    assert (ctor.method_name, ctor.signature) == ("Outer", "public Outer(int x)")
    assert ctor.text.startswith("    /** Make it. */")  # Javadoc and annotations included
    test = chunks[3]
    assert test.is_test
    assert test.method_name == "checks"
    assert not chunks[2].is_test
    assert chunks[4].signature == "static class Inner"


def test_long_method_is_split_with_signature_on_each_part() -> None:
    body = "".join(f"        step({i});\n" for i in range(30))
    text = f"class A {{\n    void run() {{\n{body}    }}\n}}\n"
    chunks = chunk_text("A.java", text, "java", default_registry(SMALL))
    _check_round_trip(chunks, text, SMALL)
    parts = [c for c in chunks if c.method_name == "run"]
    assert len(parts) > 1
    assert [c.part for c in parts] == list(range(1, len(parts) + 1))
    assert {c.signature for c in parts} == {"void run()"}
    assert {c.class_name for c in parts} == {"A"}


def test_syntax_error_falls_back_to_line_windows() -> None:
    text = "class A {\n    void f( {\n}\n"
    chunks = chunk_text("A.java", text, "java")
    assert {c.chunk_kind for c in chunks} == {"fallback"}
    _check_round_trip(chunks, text, ChunkerConfig())


def test_two_members_on_one_line_are_merged() -> None:
    text = "class A {\n    void a() {} void b() {}\n}\n"
    chunks = chunk_text("A.java", text, "java")
    _check_round_trip(chunks, text, ChunkerConfig())
    assert [c.method_name for c in chunks if c.chunk_kind == "method"] == ["a"]


def test_test_path_marks_every_chunk() -> None:
    chunks = chunk_text("src/test/java/Helper.java", SAMPLE, "java")
    assert chunks
    assert all(c.is_test for c in chunks)


@pytest.mark.parametrize("config", [ChunkerConfig(), SMALL], ids=["default", "small"])
def test_synthetic_app_every_member_is_covered(config: ChunkerConfig) -> None:
    files = sorted(APP.glob("src/**/*.java"))
    assert len(files) == 15
    registry = default_registry(config)
    for file in files:
        path = file.relative_to(APP).as_posix()
        text = file.read_text(encoding="utf-8")
        chunks = chunk_text(path, text, "java", registry)
        _check_round_trip(chunks, text, config)
        assert "fallback" not in {c.chunk_kind for c in chunks}
        structure = extract_java_structure(text, path)
        for e in structure.elements:
            if e.kind not in ("method", "constructor"):
                continue
            found = [c for c in chunks if c.class_name == e.parent and c.method_name == e.name]
            assert found, (path, e.qualified_name)
            assert min(c.start_line for c in found) <= e.start_line
            assert max(c.end_line for c in found) >= e.end_line
            assert {c.signature for c in found} == {e.signature}
            assert all(c.is_test for c in found) or not e.is_test
            if e.is_test:
                assert all(c.chunk_kind == "test" and c.is_test for c in found)
            else:
                assert all(c.chunk_kind == "method" for c in found)
