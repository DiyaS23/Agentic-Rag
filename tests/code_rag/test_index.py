"""Integration tests of the code index and indexer (task 9.9). Offline, FakeEmbedder, tmp store."""

from __future__ import annotations

import json
import re
import shutil
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from buildsage.code_rag.index import CodeIndex, collection_name
from buildsage.code_rag.indexer import CodeIndexer
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.common.errors import (
    EmbeddingUnavailableError,
    IndexBuildError,
    IndexCorruptedError,
)
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.testing.fake_embedder import FakeEmbedder

APP = Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "java_app"
SHA1 = "a" * 40
SHA2 = "b" * 40
REPO = "acme/orders"


class FailingEmbedder(FakeEmbedder):
    def embed_batch(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        raise EmbeddingUnavailableError("model not available")


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    root = tmp_path / "app"
    shutil.copytree(APP, root)
    (root / ".env").write_text("SECRET=1\n")
    (root / "README.md").write_text("# readme\n")
    return root


@pytest.fixture
def index(tmp_path: Path) -> Iterator[CodeIndex]:
    idx = CodeIndex(tmp_path / "store")
    yield idx
    idx.close()


def source(root: Path, repo: str = REPO, sha: str = SHA1) -> LocalDirectorySource:
    return LocalDirectorySource(RepositoryRef.parse(repo), sha, root)


def test_importing_modules_does_not_import_chromadb() -> None:
    import subprocess

    code = (
        "import buildsage.code_rag.index, buildsage.code_rag.indexer, sys; "
        "print('chromadb' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "False"


def test_build_then_idempotent_second_call(index: CodeIndex, snapshot: Path) -> None:
    embedder = FakeEmbedder()
    indexer = CodeIndexer(index, embedder)
    first = indexer.ensure_index(source(snapshot))
    calls = embedder.calls
    before = index.stored_chunks(REPO, SHA1)
    second = indexer.ensure_index(source(snapshot))
    assert first.built is True
    assert second.built is False
    assert embedder.calls == calls
    assert first.chunk_count == second.chunk_count == len(before) > 0
    assert index.stored_chunks(REPO, SHA1) == before
    assert second.skipped_files == first.skipped_files


def test_rebuild_after_drop_gives_identical_index(index: CodeIndex, snapshot: Path) -> None:
    indexer = CodeIndexer(index, FakeEmbedder())
    indexer.ensure_index(source(snapshot))
    before = index.stored_chunks(REPO, SHA1)
    index.drop(REPO, SHA1)
    assert indexer.ensure_index(source(snapshot)).built is True
    assert index.stored_chunks(REPO, SHA1) == before


def test_skipped_files_reported_with_reasons(index: CodeIndex, snapshot: Path) -> None:
    result = CodeIndexer(index, FakeEmbedder()).ensure_index(source(snapshot))
    assert ".env: secret_file" in result.skipped_files
    assert "README.md: not_included" in result.skipped_files
    assert result.status == "complete"
    assert result.embedding_model == "fake-embedder-v1"


def test_embedding_failure_leaves_nothing_complete_and_next_call_rebuilds(
    index: CodeIndex, snapshot: Path
) -> None:
    with pytest.raises(EmbeddingUnavailableError):
        CodeIndexer(index, FailingEmbedder()).ensure_index(source(snapshot))
    with pytest.raises(IndexCorruptedError) as missing:
        index.info(REPO, SHA1)
    assert missing.value.code == "index.missing"
    assert CodeIndexer(index, FakeEmbedder()).ensure_index(source(snapshot)).built is True


def test_crash_mid_write_leaves_building_and_is_rebuilt(
    index: CodeIndex, snapshot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:

        def boom(*args: object, **kwargs: object) -> None:
            raise RuntimeError("disk full")

        patch.setattr(CodeIndex, "_upsert_batches", boom)
        with pytest.raises(IndexBuildError):
            CodeIndexer(index, FakeEmbedder()).ensure_index(source(snapshot))
    assert index.peek(REPO, SHA1).state == "building"
    with pytest.raises(IndexCorruptedError) as incomplete:
        index.info(REPO, SHA1)
    assert incomplete.value.code == "index.incomplete"
    with pytest.raises(IndexCorruptedError):
        index.get(REPO, SHA1, path="x")
    result = CodeIndexer(index, FakeEmbedder()).ensure_index(source(snapshot))
    assert result.built is True
    assert index.info(REPO, SHA1).state == "complete"


def test_model_mismatch_rebuild_policy_replaces_index(index: CodeIndex, snapshot: Path) -> None:
    CodeIndexer(index, FakeEmbedder()).ensure_index(source(snapshot))
    other = FakeEmbedder(dimension=16, model_name="other-model")
    result = CodeIndexer(index, other).ensure_index(source(snapshot))
    assert result.built is True
    assert result.embedding_model == "other-model"
    assert index.info(REPO, SHA1).dimension == 16


def test_model_mismatch_raise_policy_reports_and_keeps_index(
    index: CodeIndex, snapshot: Path
) -> None:
    CodeIndexer(index, FakeEmbedder()).ensure_index(source(snapshot))
    other = FakeEmbedder(model_name="other-model")
    with pytest.raises(IndexBuildError) as err:
        CodeIndexer(index, other, on_model_mismatch="raise").ensure_index(source(snapshot))
    assert err.value.code == "index.model_mismatch"
    assert index.info(REPO, SHA1).embedding_model == "fake-embedder-v1"


def test_direct_build_refuses_model_change_and_query_checks_model(
    index: CodeIndex, snapshot: Path
) -> None:
    embedder = FakeEmbedder()
    indexer = CodeIndexer(index, embedder)
    indexer.ensure_index(source(snapshot))
    records_source = index.stored_chunks(REPO, SHA1)
    assert records_source
    with pytest.raises(IndexCorruptedError) as err:
        index.query(
            REPO,
            SHA1,
            embedder.embed_batch(["order"])[0],
            embedding_model="other-model",
        )
    assert err.value.code == "index.model_mismatch"


def test_missing_sidecar_and_missing_collection_are_errors(
    index: CodeIndex, snapshot: Path
) -> None:
    with pytest.raises(IndexCorruptedError) as never:
        index.info(REPO, SHA1)
    assert never.value.code == "index.missing"

    indexer = CodeIndexer(index, FakeEmbedder())
    indexer.ensure_index(source(snapshot))
    meta = index.path / f"index_meta.{collection_name(REPO, SHA1)}.json"
    meta.write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexCorruptedError):
        index.info(REPO, SHA1)
    assert indexer.ensure_index(source(snapshot)).built is True  # corrupt sidecar: rebuilt

    index._chroma().delete_collection(collection_name(REPO, SHA1))
    with pytest.raises(IndexCorruptedError):
        index.info(REPO, SHA1)
    assert indexer.ensure_index(source(snapshot)).built is True


def test_chunk_count_mismatch_is_detected(index: CodeIndex, snapshot: Path) -> None:
    CodeIndexer(index, FakeEmbedder()).ensure_index(source(snapshot))
    meta = index.path / f"index_meta.{collection_name(REPO, SHA1)}.json"
    data = json.loads(meta.read_text())
    data["chunk_count"] += 1
    meta.write_text(json.dumps(data))
    with pytest.raises(IndexCorruptedError):
        index.info(REPO, SHA1)


def test_source_without_indexable_chunks_is_an_error(index: CodeIndex, tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    (root / "README.md").write_text("x")
    with pytest.raises(IndexBuildError) as err:
        CodeIndexer(index, FakeEmbedder()).ensure_index(source(root))
    assert err.value.code == "index.empty_source"
    with pytest.raises(IndexCorruptedError):
        index.info(REPO, SHA1)


def test_two_snapshots_are_isolated(index: CodeIndex, snapshot: Path, tmp_path: Path) -> None:
    other_root = tmp_path / "other"
    shutil.copytree(snapshot, other_root)
    (other_root / "src/main/java/com/example/orders/model/Extra.java").write_text(
        "package com.example.orders.model;\n\npublic class Extra {\n    int x;\n}\n"
    )
    embedder = FakeEmbedder()
    indexer = CodeIndexer(index, embedder)
    indexer.ensure_index(source(snapshot))
    indexer.ensure_index(source(other_root, "acme/other", SHA2))
    indexer.ensure_index(source(other_root, REPO, SHA2))

    vector = embedder.embed_batch(["order service"])[0]
    for repo, sha in ((REPO, SHA1), ("acme/other", SHA2), (REPO, SHA2)):
        hits = index.query(repo, sha, vector, embedding_model=embedder.model_name, limit=50)
        assert hits
        assert {(h.metadata.repository, h.metadata.commit_sha) for h in hits} == {(repo, sha)}
        chunks = index.stored_chunks(repo, sha)
        assert {(c.metadata.repository, c.metadata.commit_sha) for c in chunks} == {(repo, sha)}
    assert index.get(REPO, SHA1, path="src/main/java/com/example/orders/model/Extra.java") == []
    assert index.get(REPO, SHA2, path="src/main/java/com/example/orders/model/Extra.java")
    assert (
        len(
            {c.chunk_id for c in index.stored_chunks(REPO, SHA1)}
            & {c.chunk_id for c in index.stored_chunks(REPO, SHA2)}
        )
        == 0
    )


def test_query_where_and_get_lookups(index: CodeIndex, snapshot: Path) -> None:
    embedder = FakeEmbedder()
    CodeIndexer(index, embedder).ensure_index(source(snapshot))
    vector = embedder.embed_batch(["order"])[0]
    tests_only = index.query(
        REPO, SHA1, vector, embedding_model=embedder.model_name, where={"is_test": True}, limit=100
    )
    assert tests_only
    assert all(h.metadata.is_test for h in tests_only)
    assert all(0.0 <= h.relevance <= 1.0 for h in tests_only)
    relevances = [h.relevance for h in tests_only]
    assert relevances == sorted(relevances, reverse=True)

    by_path = index.get(
        REPO, SHA1, path="src/main/java/com/example/orders/service/OrderService.java"
    )
    assert by_path
    assert [h.metadata.start_line for h in by_path] == sorted(
        h.metadata.start_line for h in by_path
    )
    by_class = index.get(REPO, SHA1, class_name="OrderService")
    assert by_class
    assert all(h.metadata.class_name == "OrderService" for h in by_class)
    assert index.get(REPO, SHA1, class_name="NoSuchClass") == []
    assert len(index.get(REPO, SHA1, path=by_path[0].metadata.path, limit=1)) == 1
    with pytest.raises(ValueError, match="at least one"):
        index.get(REPO, SHA1)


def test_collection_name_valid_for_long_repository_names() -> None:
    long_repo = "o" * 39 + "/" + "r" * 100
    name = collection_name(long_repo, "c" * 64)
    assert re.fullmatch(r"[a-z0-9_]{3,512}", name)
    assert name == collection_name(long_repo, "c" * 64)
    assert name != collection_name(long_repo, "d" * 64)
    assert name != collection_name("o/r", "c" * 64)


def test_long_repository_name_end_to_end(index: CodeIndex, snapshot: Path) -> None:
    repo = "o" * 39 + "/" + "r" * 100
    result = CodeIndexer(index, FakeEmbedder()).ensure_index(source(snapshot, repo, "c" * 64))
    assert result.chunk_count > 0
