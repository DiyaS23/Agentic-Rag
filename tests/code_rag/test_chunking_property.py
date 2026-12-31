"""Property test for code chunk round trip (task 9.6).

Feature: buildsage-requirements, Property 9: Code chunk round trip

For any source file, every chunk produced by the default registry has
``1 <= start_line <= end_line <= line_count``, its text equals the file lines in that range
(except documented pieces of an over-long line), and no chunk exceeds the configured limits.

**Validates: Requirements 6.3, 6.4**
"""

from __future__ import annotations

from itertools import pairwise

from hypothesis import given
from hypothesis import strategies as st

from buildsage.code_rag.chunking import (
    ChunkerConfig,
    CodeChunk,
    chunk_text,
    default_registry,
)
from buildsage.code_rag.metadata import build_chunk_record
from buildsage.contracts.pipeline import RepositoryRef

REPO = RepositoryRef.parse("acme/orders")
SHA = "abc1234def5678"
MODEL = "BAAI/bge-small-en-v1.5"
VERSION = "v1"


# --- Independent oracle -----------------------------------------------------------------------


def oracle_lines(text: str) -> list[str]:
    """Split on ``\\n``, ``\\r\\n`` and lone ``\\r`` only, keeping terminators."""
    lines: list[str] = []
    start = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\r":
            end = i + 2 if text[i + 1 : i + 2] == "\n" else i + 1
            lines.append(text[start:end])
            start = i = end
        elif ch == "\n":
            lines.append(text[start : i + 1])
            start = i = i + 1
        else:
            i += 1
    if start < len(text):
        lines.append(text[start:])
    return lines


# --- Generators -------------------------------------------------------------------------------

_word = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs", "Cc", "Zl", "Zp"), blacklist_characters="\x85"
    ),
    max_size=12,
)
_ident = st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,10}", fullmatch=True)
_garbage = st.text(max_size=30)  # may hold \x85, \u2028, control chars, braces
_huge = st.integers(min_value=50, max_value=600).map(lambda n: "x" * n)
_indent = st.sampled_from(["", " ", "  ", "    ", "\t"])


def _lines_strategy(*choices: st.SearchStrategy[str]) -> st.SearchStrategy[list[str]]:
    return st.lists(st.one_of(*choices, st.just(""), _garbage), max_size=40)


_java_line = st.one_of(
    _ident.map(lambda n: f"package com.example.{n};"),
    _ident.map(lambda n: f"import java.util.{n};"),
    _ident.map(lambda n: f"public class {n} {{"),
    _ident.map(lambda n: f"    public void {n}(int a) {{"),
    _ident.map(lambda n: f"    @Test void {n}() {{ assert true; }}"),
    st.sampled_from(["    }", "}", "{", "}}}", "{{{", "    return 0;", "// comment", "/*", "*/"]),
    _huge,
    _word,
)
_pom_line = st.one_of(
    st.sampled_from(
        [
            "<project>",
            "</project>",
            "  <dependencies>",
            "  </dependencies>",
            "  <build>",
            "  </build>",
            "  <properties/>",
            "  <properties>",
            "  </properties>",
            "  <dependencyManagement>",
            "  </dependencyManagement>",
            "    <dependency>",
            "    </dependency>",
            "<!-- comment",
            "-->",
            "<![CDATA[",
            "]]>",
            "<?xml version='1.0'?>",
        ]
    ),
    _ident.map(lambda n: f"    <{n}>v</{n}>"),
    _huge,
    _word,
)
_gradle_line = st.one_of(
    st.sampled_from(
        [
            "dependencies {",
            "plugins {",
            "repositories {",
            "}",
            "{",
            "/* block",
            "end */",
            "// } comment",
            "    implementation 'a:b:1' // {",
            '    api "x:y:${v}}"',
        ]
    ),
    _ident.map(lambda n: f"id '{n}'"),
    _huge,
    _word,
)
_docker_line = st.one_of(
    st.sampled_from(
        [
            "FROM eclipse-temurin:17 AS build",
            "from alpine",
            "FROM",
            "# comment",
            "RUN mvn \\",
            "    -DskipTests \\",
            "    package",
            "COPY . .",
            'CMD ["java"]',
        ]
    ),
    _huge,
    _word,
)
_yaml_line = st.one_of(
    _ident.map(lambda n: f"{n}:"),
    _ident.map(lambda n: f"  {n}:"),
    _ident.map(lambda n: f"    {n}: value"),
    st.sampled_from(["---", "# c", "  # c", "- item", "  - item", "jobs:", "  build:"]),
    _huge,
    _word,
)
_props_line = st.one_of(
    _ident.map(lambda n: f"{n}=value"),
    _ident.map(lambda n: f"{n}=a\\"),
    st.sampled_from(["# comment", "! comment", "   continued", "continued\\"]),
    _huge,
    _word,
)

_member = st.one_of(
    _ident.map(lambda n: f"    private int {n};"),
    _ident.map(
        lambda n: f"    /** Doc of {n}. */\n    @Test\n    void t_{n}() {{\n        run();\n    }}"
    ),
    _ident.map(lambda n: f"    public int m_{n}(int a) {{\n        return a;\n\n    }}"),
    _ident.map(lambda n: f"    A_{n}() {{ }}"),
    _ident.map(
        lambda n: f"    static class In_{n} {{\n        int f;\n        void g() {{ }}\n    }}"
    ),
    _ident.map(lambda n: "    void long_" + n + "() {\n" + "        x();\n" * 30 + "    }"),
    _huge.map(lambda h: f'    String s = "{h}";'),
    st.just("    void a() {} void b() {}"),
)


@st.composite
def valid_java(draw: st.DrawFn) -> str:
    """A syntactically valid Java file, corrupted by one deleted line some of the time."""
    members = draw(st.lists(_member, max_size=8))
    header = ["package p;", "", "import java.util.List;", "", "/** Doc. */", "@Service"]
    lines = [*header, "public class A {", *members, "}"]
    text = "\n".join(lines) + "\n"
    if draw(st.booleans()):
        parts = text.split("\n")
        parts.pop(draw(st.integers(min_value=0, max_value=len(parts) - 1)))
        text = "\n".join(parts)
    return text


_eol = st.sampled_from(["\n", "\r\n", "\r"])


@st.composite
def _join(draw: st.DrawFn, lines: list[str]) -> str:
    """Join lines with mixed terminators and an optional missing final newline."""
    out = ""
    mixed = draw(st.booleans())
    fixed = draw(_eol)
    for index, line in enumerate(lines):
        last = index == len(lines) - 1
        eol = draw(_eol) if mixed else fixed
        if last and draw(st.booleans()):
            eol = ""
        out += line + eol
    return out


_names = {
    "java": (["App.java", "OrderTest.java", "src/test/java/FooTests.java"], "java", _java_line),
    "pom": (["pom.xml", "module/pom.xml"], "build", _pom_line),
    "gradle": (["build.gradle", "app/build.gradle.kts"], "build", _gradle_line),
    "docker": (["Dockerfile", "svc/Dockerfile.prod", "app.dockerfile"], "container", _docker_line),
    "yaml": (["config.yml", ".github/workflows/ci.yaml"], "config", _yaml_line),
    "props": (["application.properties", ".env.example"], "config", _props_line),
}


@st.composite
def source_files(draw: st.DrawFn) -> tuple[str, str, str]:
    """A ``(path, file_kind, text)`` triple routed to one chunker."""
    key = draw(st.sampled_from([*sorted(_names), "java_valid", "java_valid"]))
    if key == "java_valid":
        path = draw(st.sampled_from(["A.java", "src/test/java/FooTests.java"]))
        return path, "java", draw(valid_java())
    paths, file_kind, line_strategy = _names[key]
    path = draw(st.sampled_from(paths))
    shape = draw(st.sampled_from(["normal", "normal", "empty", "blank", "huge"]))
    if shape == "empty":
        return path, file_kind, ""
    if shape == "blank":
        blanks = draw(st.lists(st.sampled_from(["", " ", "\t", "  "]), min_size=1, max_size=8))
        return path, file_kind, draw(_join(blanks))
    if shape == "huge":
        lines = [draw(_huge), draw(_huge)] if draw(st.booleans()) else [draw(_huge)]
        return path, file_kind, draw(_join(lines))
    lines = draw(_lines_strategy(line_strategy))
    return path, file_kind, draw(_join(lines))


@st.composite
def chunker_configs(draw: st.DrawFn) -> ChunkerConfig:
    max_lines = draw(st.integers(min_value=1, max_value=12))
    max_chars = draw(st.one_of(st.integers(1, 40), st.integers(40, 400), st.just(4000)))
    overlap = draw(st.integers(min_value=0, max_value=max_lines - 1))
    return ChunkerConfig(
        max_chunk_lines=max_lines, max_chunk_chars=max_chars, window_overlap_lines=overlap
    )


# --- Property ---------------------------------------------------------------------------------


def _check(path: str, file_kind: str, text: str, config: ChunkerConfig) -> list[CodeChunk]:
    registry = default_registry(config)
    chunks = chunk_text(path, text, file_kind, registry)

    # 4. determinism (and file order)
    assert chunks == chunk_text(path, text, file_kind, default_registry(config))
    order = [(c.start_line, c.end_line, c.part or 0) for c in chunks]
    assert order == sorted(order)

    lines = oracle_lines(text)
    count = len(lines)
    if count == 0:
        assert chunks == []

    covered: set[int] = set()
    for chunk in chunks:
        start, end = chunk.start_line, chunk.end_line
        # 1. bounds
        assert 1 <= start <= end <= count, (chunk, count)
        # 3. size
        assert end - start + 1 <= config.max_chunk_lines
        assert len(chunk.text) <= config.max_chunk_chars
        # 2. text equality, or a documented piece of an over-long line
        full = "".join(lines[start - 1 : end])
        if start == end and len(lines[start - 1]) > config.max_chunk_chars:
            assert chunk.part is not None
            # ``part`` numbers the pieces of the whole block, not of one line, so only
            # require that the piece is a substring of its line.
            assert chunk.text in lines[start - 1]
        else:
            assert chunk.text == full
        covered.update(range(start, end + 1))

    # Pieces of one over-long line, when none were dropped as blank, rebuild the line.
    pieces: dict[int, list[CodeChunk]] = {}
    for chunk in chunks:
        if chunk.start_line == chunk.end_line and chunk.part is not None:
            pieces.setdefault(chunk.start_line, []).append(chunk)
    for number, group in pieces.items():
        line = lines[number - 1]
        if len(line) > config.max_chunk_chars:
            parts = [c.part for c in group]
            assert parts == sorted(parts)
            if len(group) == -(-len(line) // config.max_chunk_chars):
                assert "".join(c.text for c in group) == line
                assert all(b - a == 1 for a, b in pairwise(parts))

    # 5. coverage of non-blank lines
    for number, line in enumerate(lines, start=1):
        if line.strip():
            assert number in covered, (number, line)

    # 6. records build, chunk IDs are unique within the file
    ids = {
        build_chunk_record(
            chunk,
            repository=REPO,
            commit_sha=SHA,
            embedding_model=MODEL,
            index_version=VERSION,
        ).chunk_id
        for chunk in chunks
    }
    assert len(ids) == len(chunks)
    return chunks


@given(file=source_files(), config=chunker_configs())
def test_property_9_code_chunk_round_trip(
    file: tuple[str, str, str], config: ChunkerConfig
) -> None:
    """Feature: buildsage-requirements, Property 9: Code chunk round trip

    **Validates: Requirements 6.3, 6.4**
    """
    path, file_kind, text = file
    _check(path, file_kind, text, config)


@given(file=source_files())
def test_property_9_default_config(file: tuple[str, str, str]) -> None:
    """Feature: buildsage-requirements, Property 9: Code chunk round trip (default limits)

    **Validates: Requirements 6.3, 6.4**
    """
    path, file_kind, text = file
    _check(path, file_kind, text, ChunkerConfig())
