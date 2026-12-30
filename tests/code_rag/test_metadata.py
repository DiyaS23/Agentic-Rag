"""Unit tests for the code metadata builder and chunk IDs (task 9.7)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from buildsage.code_rag.chunking import CodeChunk, chunk_file
from buildsage.code_rag.filtering import FileFilter
from buildsage.code_rag.metadata import (
    MAX_HEADER_CHARS,
    ChunkMetadataError,
    ChunkRecord,
    build_chunk_record,
    build_chunk_records,
    derive_chunk_id,
    language_for,
)
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.contracts.evidence import derive_evidence_id
from buildsage.contracts.pipeline import RepositoryRef

APP = Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "java_app"
SHA = "abc1234def5678"
REPO = RepositoryRef.parse("acme/orders")
MODEL = "BAAI/bge-small-en-v1.5"
VERSION = "v1"
# sha256 of ["acme/orders","abc1234def5678","src/A.java",1,5,null], computed outside the module.
PINNED_ID = "code_64a313ad180f86672d1d8c13ee50cd38"

BASE = CodeChunk(
    path="src/main/java/A.java",
    start_line=3,
    end_line=9,
    text="class A {}\n",
    chunk_kind="class",
    file_kind="java",
)


def build(
    chunk: CodeChunk = BASE,
    *,
    commit_sha: str = SHA,
    embedding_model: str = MODEL,
    index_version: str = VERSION,
) -> ChunkRecord:
    return build_chunk_record(
        chunk,
        repository=REPO,
        commit_sha=commit_sha,
        embedding_model=embedding_model,
        index_version=index_version,
    )


def test_id_is_stable_and_pinned() -> None:
    first = derive_chunk_id("acme/orders", SHA, "src/A.java", 1, 5, None)
    assert first == derive_chunk_id("acme/orders", SHA, "src/A.java", 1, 5, None)
    assert first == PINNED_ID
    assert len(first) == 37


def test_id_sensitive_to_each_identity_field() -> None:
    base = ("acme/orders", SHA, "a.java", 1, 5, None)
    ids = {derive_chunk_id(*base)}
    variants = [
        ("acme/other", SHA, "a.java", 1, 5, None),
        ("acme/orders", "abc1234def5679", "a.java", 1, 5, None),
        ("acme/orders", SHA, "b.java", 1, 5, None),
        ("acme/orders", SHA, "a.java", 2, 5, None),
        ("acme/orders", SHA, "a.java", 1, 6, None),
        ("acme/orders", SHA, "a.java", 1, 5, 1),
        ("acme/orders", SHA, "a.java", 1, 5, 2),
    ]
    ids.update(derive_chunk_id(*v) for v in variants)
    assert len(ids) == 1 + len(variants)


def test_id_ignores_text_and_embedding_model() -> None:
    a = build_chunk_record(
        BASE, repository=REPO, commit_sha=SHA, embedding_model="m1", index_version="v1"
    )
    b = build_chunk_record(
        replace(BASE, text="other\n", signature="s"),
        repository=REPO,
        commit_sha=SHA,
        embedding_model="m2",
        index_version="v2",
    )
    assert a.chunk_id == b.chunk_id


def test_java_app_records_are_valid() -> None:
    result = FileFilter().filter(LocalDirectorySource(REPO, SHA, APP))
    assert result.included
    chunks = [c for f in result.included for c in chunk_file(f)]
    records = build_chunk_records(
        chunks, repository=REPO, commit_sha=SHA, embedding_model=MODEL, index_version=VERSION
    )
    assert len(records) == len(chunks)
    assert len({r.chunk_id for r in records}) == len(records)
    for chunk, record in zip(chunks, records, strict=True):
        meta = record.metadata
        assert meta.chunk_id == record.chunk_id
        assert (meta.start_line, meta.end_line) == (chunk.start_line, chunk.end_line)
        assert meta.path == chunk.path == record.code_ref.path
        assert (record.code_ref.start_line, record.code_ref.end_line) == (
            chunk.start_line,
            chunk.end_line,
        )
        assert meta.is_test == chunk.is_test
        assert meta.repository == "acme/orders"
        assert record.evidence_id == derive_evidence_id(record.code_ref)
        assert record.embedding_text.endswith(chunk.text)
        assert record.embedding_text.startswith(f"path: {chunk.path}\nkind: {chunk.chunk_kind}\n")


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(ChunkMetadataError, match="Duplicate"):
        build_chunk_records(
            [BASE, BASE],
            repository=REPO,
            commit_sha=SHA,
            embedding_model=MODEL,
            index_version=VERSION,
        )


def test_embedding_text_header_and_symbol() -> None:
    chunk = replace(
        BASE,
        chunk_kind="method",
        class_name="A",
        method_name="run",
        signature="void run(\nint x)" + "x" * 400,
    )
    record = build_chunk_record(
        chunk, repository=REPO, commit_sha=SHA, embedding_model=MODEL, index_version=VERSION
    )
    header, _, body = record.embedding_text.partition("\n\n")
    assert body == chunk.text
    assert len(header) <= MAX_HEADER_CHARS
    assert "class: A\nmethod: run\nsignature: void run( int x)" in header
    assert record.code_ref.symbol == "run"


@pytest.mark.parametrize(
    ("path", "language"),
    [
        ("src/A.java", "java"),
        ("pom.xml", "xml"),
        ("build.gradle", "groovy"),
        ("app/build.gradle.kts", "kotlin"),
        ("Dockerfile", "dockerfile"),
        ("Dockerfile.dev", "dockerfile"),
        ("x/prod.dockerfile", "dockerfile"),
        (".github/workflows/ci.yml", "yaml"),
        ("application.properties", "properties"),
        ("gradle.properties", "properties"),
        (".dockerignore", None),
        ("README", None),
    ],
)
def test_language_mapping(path: str, language: str | None) -> None:
    assert language_for(path) == language


@pytest.mark.parametrize("path", ["/etc/passwd", "a/../b.java", "a\\b.java", "a\nb.java", ""])
def test_unsafe_path_rejected(path: str) -> None:
    with pytest.raises(ChunkMetadataError):
        build(replace(BASE, path=path))


@pytest.mark.parametrize("sha", ["", "XYZ", "abc", "ABCDEF1"])
def test_bad_sha_rejected(sha: str) -> None:
    with pytest.raises(ChunkMetadataError):
        build(commit_sha=sha)


def test_empty_model_and_version_rejected() -> None:
    with pytest.raises(ChunkMetadataError):
        build(embedding_model=" ")
    with pytest.raises(ChunkMetadataError):
        build(index_version="")
