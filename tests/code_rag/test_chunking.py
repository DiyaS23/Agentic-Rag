"""Unit tests for fallback and block chunkers (task 9.5). Java: test_java_chunking.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from buildsage.code_rag.chunking import (
    ChunkerConfig,
    ChunkerRegistry,
    CodeChunk,
    FallbackChunker,
    StructureParseError,
    chunk_file,
    chunk_text,
    decode_text,
    default_registry,
    is_test_path,
    split_lines,
)
from buildsage.code_rag.filtering import IncludedFile

APP = Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "java_app"
SMALL = ChunkerConfig(max_chunk_lines=4, max_chunk_chars=200, window_overlap_lines=1)


def file_kind_of(rel: str) -> str:
    if rel.endswith(".java"):
        return "java"
    if rel.startswith(".github/workflows/"):
        return "workflow"
    if rel == "pom.xml":
        return "build"
    if rel in ("Dockerfile", ".dockerignore"):
        return "container"
    return "config"


def read(rel: str) -> str:
    return decode_text((APP / rel).read_bytes())


def check_invariants(chunks: list[CodeChunk], text: str, config: ChunkerConfig) -> None:
    lines = split_lines(text)
    covered: set[int] = set()
    previous = (0, 0)
    for chunk in chunks:
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
        assert chunk.end_line - chunk.start_line + 1 <= config.max_chunk_lines
        assert len(chunk.text) <= config.max_chunk_chars
        whole = "".join(lines[chunk.start_line - 1 : chunk.end_line])
        if chunk.start_line == chunk.end_line and chunk.text != whole:
            assert chunk.part is not None  # piece of an over-long line
            assert chunk.text in whole
        else:
            assert chunk.text == whole
        assert (chunk.start_line, chunk.end_line) >= previous or chunk.start_line >= previous[0]
        previous = (chunk.start_line, chunk.end_line)
        covered.update(range(chunk.start_line, chunk.end_line + 1))
    for number, line in enumerate(lines, start=1):
        if line.strip():
            assert number in covered, f"line {number} not covered"


def bounds(chunks: list[CodeChunk]) -> list[tuple[int, int]]:
    return [(c.start_line, c.end_line) for c in chunks]


def test_split_lines_endings() -> None:
    assert split_lines("") == []
    assert split_lines("a\n") == ["a\n"]
    assert split_lines("a\r\nb\rc") == ["a\r\n", "b\r", "c"]


def test_is_test_path() -> None:
    assert is_test_path("src/test/java/A.java")
    assert is_test_path("app/src/test/resources/x.properties")
    assert is_test_path("src/main/java/FooTest.java")
    assert is_test_path("src/main/java/FooTests.java")
    assert not is_test_path("src/main/java/Foo.java")
    assert not is_test_path("src/testing/Foo.java")


def test_empty_and_blank_files_give_no_chunks() -> None:
    for path, kind in [("A.java", "java"), ("pom.xml", "build"), ("a.yml", "config")]:
        assert chunk_text(path, "", kind) == []
    assert chunk_text("A.java", "\n\n  \n", "java") == []


def test_java_with_syntax_errors_uses_fallback_windows_with_overlap() -> None:
    text = "".join(f"line {i}\n" for i in range(1, 11))  # not valid Java
    chunks = chunk_text("src/main/java/A.java", text, "java", default_registry(SMALL))
    assert {c.chunk_kind for c in chunks} == {"fallback"}
    assert bounds(chunks) == [(1, 4), (4, 7), (7, 10)]
    assert [c.part for c in chunks] == [1, 2, 3]
    check_invariants(chunks, text, SMALL)


def test_small_java_file_is_single_unnumbered_chunk() -> None:
    chunks = chunk_text("A.java", "class A {}\n", "java")
    assert len(chunks) == 1
    assert chunks[0].part is None
    assert chunks[0].chunk_kind == "class"
    assert chunks[0].class_name == "A"
    assert chunks[0].file_kind == "java"
    assert not chunks[0].is_test


def test_test_flag_from_path() -> None:
    chunks = chunk_text("src/test/java/FooTest.java", "class FooTest {}\n", "java")
    assert chunks[0].is_test


def test_zero_overlap_windows() -> None:
    config = ChunkerConfig(max_chunk_lines=3, max_chunk_chars=100, window_overlap_lines=0)
    text = "a\nb\nc\nd\ne\n"
    chunks = FallbackChunker(config).chunk("x.txt", text, "config")
    assert bounds(chunks) == [(1, 3), (4, 5)]


def test_char_limit_splits_windows() -> None:
    config = ChunkerConfig(max_chunk_lines=50, max_chunk_chars=20, window_overlap_lines=1)
    text = "".join("0123456789\n" for _ in range(6))  # 11 chars per line
    chunks = FallbackChunker(config).chunk("x.txt", text, "config")
    assert all(len(c.text) <= 20 for c in chunks)
    assert bounds(chunks) == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)]
    check_invariants(chunks, text, config)


def test_crlf_and_no_final_newline() -> None:
    text = "a=1\r\nb=2\r\n\r\nc=3"
    chunks = chunk_text("app.properties", text, "config")
    assert [c.text for c in chunks] == ["a=1\r\nb=2\r\n\r\n", "c=3"]
    assert bounds(chunks) == [(1, 3), (4, 4)]
    check_invariants(chunks, text, ChunkerConfig())


def test_single_huge_line_is_cut_and_round_trips() -> None:
    config = ChunkerConfig(max_chunk_lines=10, max_chunk_chars=50, window_overlap_lines=2)
    huge = "x" * 130
    text = f"first\n{huge}\nlast\n"
    chunks = FallbackChunker(config).chunk("big.txt", text, "config")
    pieces = [c for c in chunks if c.start_line == 2]
    assert [c.part for c in pieces] == [2, 3, 4]  # numbered across the whole split range
    assert all(len(c.text) <= 50 for c in pieces)
    assert "".join(c.text for c in pieces) == huge + "\n"
    assert chunks[0].text == "first\n"
    assert chunks[-1].text == "last\n"
    check_invariants(chunks, text, config)


def test_pom_blocks() -> None:
    text = read("pom.xml")
    chunks = chunk_text("pom.xml", text, "build")
    assert {c.chunk_kind for c in chunks} == {"build"}
    starts = {c.start_line: c.text for c in chunks}
    lines = split_lines(text)
    by_open = {
        tag: next(i for i, line in enumerate(lines, 1) if line.strip() == tag)
        for tag in ("<properties>", "<dependencies>", "<build>")
    }
    for tag, number in by_open.items():
        assert starts[number].startswith(f"  {tag}")
        assert starts[number].rstrip().endswith(tag.replace("<", "</"))
    assert starts[1].startswith("<?xml")
    assert starts[len(lines)].strip() == "</project>"
    check_invariants(chunks, text, ChunkerConfig())


def test_pom_ignores_nested_and_commented_blocks() -> None:
    text = (
        "<project>\n"
        "  <!-- <dependencies> -->\n"
        "  <profiles><profile>\n"
        "    <build><plugins/></build>\n"
        "  </profile></profiles>\n"
        "  <dependencyManagement>\n"
        "    <dependencies>\n"
        "    </dependencies>\n"
        "  </dependencyManagement>\n"
        "</project>\n"
    )
    chunks = chunk_text("pom.xml", text, "build")
    assert bounds(chunks) == [(1, 5), (6, 9), (10, 10)]


def test_large_pom_block_is_split() -> None:
    deps = "".join(f"    <dependency>{i}</dependency>\n" for i in range(10))
    text = f"<project>\n  <dependencies>\n{deps}  </dependencies>\n</project>\n"
    chunks = chunk_text("pom.xml", text, "build", default_registry(SMALL))
    block = [c for c in chunks if c.part is not None]
    assert len(block) >= 3
    check_invariants(chunks, text, SMALL)


def test_gradle_blocks() -> None:
    text = (
        "// build\n"
        "plugins {\n"
        "    id 'java'\n"
        "}\n"
        "repositories { mavenCentral() }\n"
        "dependencies {\n"
        "    implementation 'a:b:1' // }\n"
        '    testImplementation("x:{y}:1")\n'
        "}\n"
        "tasks.test { useJUnitPlatform() }\n"
    )
    chunks = chunk_text("build.gradle", text, "build")
    assert bounds(chunks) == [(1, 1), (2, 4), (5, 5), (6, 9), (10, 10)]
    assert chunks[3].text.startswith("dependencies {")
    check_invariants(chunks, text, ChunkerConfig())


def test_dockerfile_stages() -> None:
    text = read("Dockerfile")
    chunks = chunk_text("Dockerfile", text, "container")
    assert {c.chunk_kind for c in chunks} == {"container"}
    assert len(chunks) == 2
    assert chunks[0].text.startswith("# Stage 1")
    assert chunks[1].text.startswith("# Stage 2")
    assert chunks[1].text.rstrip().endswith('"app.jar"]')
    check_invariants(chunks, text, ChunkerConfig())


def test_dockerfile_continuation_and_header() -> None:
    text = "ARG V=1\nFROM a\nRUN x \\\n  FROM y \\\n  && z\nFROM b\nCMD c\n"
    chunks = chunk_text("Dockerfile", text, "container")
    assert bounds(chunks) == [(1, 1), (2, 5), (6, 7)]


def test_properties_groups() -> None:
    text = read("src/main/resources/application.properties")
    chunks = chunk_text("src/main/resources/application.properties", text, "config")
    assert {c.chunk_kind for c in chunks} == {"config"}
    assert len(chunks) >= 1
    check_invariants(chunks, text, ChunkerConfig())
    grouped = "# db\na=1\nb=2\n\nc=3\n# note\nd=4 \\\n  more\n\n"
    got = chunk_text("x.properties", grouped, "config")
    assert bounds(got) == [(1, 4), (5, 5), (6, 9)]
    assert chunk_text(".env.example", "A=1\n\nB=2\n", "config")[1].text == "B=2\n"


def test_yaml_top_level_keys() -> None:
    text = "# header\nname: ci\non:\n  push:\n    branches: [main]\n\njobs:\n  a: 1\n"
    chunks = chunk_text("a.yml", text, "config")
    assert bounds(chunks) == [(1, 2), (3, 6), (7, 8)]
    check_invariants(chunks, text, ChunkerConfig())


def test_workflow_file_splits_jobs_when_large() -> None:
    text = read(".github/workflows/ci.yml")
    path = ".github/workflows/ci.yml"
    config = ChunkerConfig(max_chunk_lines=15, max_chunk_chars=2000, window_overlap_lines=2)
    chunks = chunk_text(path, text, "workflow", default_registry(config))
    assert {c.chunk_kind for c in chunks} == {"config"}
    texts = [c.text for c in chunks]
    assert any(t.startswith("jobs:\n  build:") for t in texts)
    assert any(t.startswith("  test:") for t in texts)
    assert any(t.startswith("  docker:") for t in texts)
    check_invariants(chunks, text, config)


def test_workflow_default_limits_give_top_level_blocks() -> None:
    text = read(".github/workflows/ci.yml")
    chunks = chunk_text(".github/workflows/ci.yml", text, "workflow")
    keys = [next(x for x in c.text.splitlines() if not x.startswith("#")) for c in chunks]
    assert keys == ["name: ci", "on:", "jobs:"]
    assert chunks[0].text.startswith("# Fixture only")


def test_over_limit_blocks_are_split_in_all_chunkers() -> None:
    samples = {
        "build.gradle": ("build", "dependencies {\n" + "  implementation 'a'\n" * 12 + "}\n"),
        "Dockerfile": ("container", "FROM a\n" + "RUN x\n" * 12),
        "a.properties": ("config", "".join(f"k{i}=v\n" for i in range(12))),
        "a.yml": ("config", "k:\n" + "  - item\n" * 12),
    }
    for path, (kind, text) in samples.items():
        chunks = chunk_text(path, text, kind, default_registry(SMALL))
        assert len(chunks) >= 3, path
        if path != "a.yml":  # YAML splits per second-level key, so no window parts
            assert all(c.part is not None for c in chunks), path
        check_invariants(chunks, text, SMALL)


def test_registry_extension_and_parse_failure_fallback() -> None:
    registry = default_registry()
    seen: list[str] = []

    class Structural:
        def chunk(self, path: str, text: str, file_kind: str) -> list[CodeChunk]:
            seen.append(path)
            if "broken" in text:
                raise StructureParseError("syntax error")
            return [CodeChunk(path, 1, 1, text, "class", file_kind)]

    registry.register(Structural(), file_kind="java")
    ok = registry.chunk("A.java", "class A {}\n", "java")
    assert ok[0].chunk_kind == "class"
    bad = registry.chunk("B.java", "broken\n", "java")
    assert bad[0].chunk_kind == "fallback"
    assert seen == ["A.java", "B.java"]
    with pytest.raises(ValueError, match="file_kind or name_pattern"):
        registry.register(Structural())


def test_registry_name_beats_kind() -> None:
    registry = ChunkerRegistry(FallbackChunker())
    marker = default_registry().select("pom.xml", "build")
    registry.register(marker, name_pattern="pom.xml")
    assert registry.select("sub/pom.xml", "build") is marker
    assert registry.select("sub/other.xml", "build") is registry.fallback


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="max_chunk_lines"):
        ChunkerConfig(max_chunk_lines=0)
    with pytest.raises(ValueError, match="max_chunk_chars"):
        ChunkerConfig(max_chunk_chars=0)
    with pytest.raises(ValueError, match="window_overlap_lines"):
        ChunkerConfig(max_chunk_lines=3, window_overlap_lines=3)


def test_determinism() -> None:
    text = read("pom.xml")
    assert chunk_text("pom.xml", text, "build") == chunk_text("pom.xml", text, "build")
    assert chunk_text("A.java", text, "java", default_registry(SMALL)) == chunk_text(
        "A.java", text, "java", default_registry(SMALL)
    )


@pytest.mark.parametrize("config", [ChunkerConfig(), SMALL], ids=["default", "small"])
def test_every_dataset_file_satisfies_invariants(config: ChunkerConfig) -> None:
    registry = default_registry(config)
    files = [p for p in sorted(APP.rglob("*")) if p.is_file()]
    kinds = set()
    for file in files:
        rel = file.relative_to(APP).as_posix()
        kind = file_kind_of(rel)
        text = decode_text(file.read_bytes())
        chunks = chunk_text(rel, text, kind, registry)
        check_invariants(chunks, text, config)
        assert chunks, rel
        if kind == "java":
            assert "fallback" not in {c.chunk_kind for c in chunks}
        kinds.add(kind)
        assert all(c.is_test == is_test_path(rel) for c in chunks)
    assert {"java", "build", "container", "config", "workflow"} <= kinds


def test_chunk_file_decodes_bytes_with_replacement() -> None:
    data = b"k=caf\xe9\n"
    file = IncludedFile("a.properties", len(data), "config", data)
    chunks = chunk_file(file)
    assert chunks[0].text == "k=caf\ufffd\n"
