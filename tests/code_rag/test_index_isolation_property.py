"""Property test for code index isolation (task 9.10).

Feature: buildsage-requirements, Property 10: Code index isolation

For any two snapshots that differ in repository, commit SHA or both, indexed into one shared
store, every result of a query or exact lookup scoped to one snapshot carries only that
snapshot's repository and commit SHA. The snapshots often hold identical files, so their vectors
collide and the nearest neighbour across snapshots is a perfect match.

**Validates: Requirements 6.7**
"""

from __future__ import annotations

import itertools
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from buildsage.code_rag.index import CodeHit, CodeIndex, collection_name
from buildsage.code_rag.indexer import CodeIndexer
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.testing.fake_embedder import FakeEmbedder

REPOS = ["acme/orders", "acme/billing", "other/orders", "Acme/orders"]
SHAS = ["a" * 40, "b" * 40, "abc1234", "abc1235"]

_counter = itertools.count()


@pytest.fixture(scope="module")
def workspace() -> Iterator[tuple[Path, CodeIndex]]:
    root = Path(tempfile.mkdtemp(prefix="isolation-"))
    index = CodeIndex(root / "store")
    yield root, index
    index.close()
    shutil.rmtree(root, ignore_errors=True)


# --- Strategies -------------------------------------------------------------------------------
_names = st.sampled_from(["Order", "Invoice", "Cart", "Payment", "Stock"])
_methods = st.lists(
    st.sampled_from(["total", "cancel", "apply", "load", "validate"]),
    min_size=1,
    max_size=3,
    unique=True,
)


@st.composite
def java_files(draw: st.DrawFn) -> tuple[str, str]:
    cls = draw(_names)
    is_test = draw(st.booleans())
    methods = draw(_methods)
    if is_test:
        name, path = f"{cls}Test", f"src/test/java/com/acme/{cls}Test.java"
    else:
        name, path = cls, f"src/main/java/com/acme/{cls}.java"
    body = "\n".join(
        f"    public int {m}(int x) {{\n        return x + {len(m)};\n    }}\n" for m in methods
    )
    return path, f"package com.acme;\n\npublic class {name} {{\n{body}}}\n"


@st.composite
def trees(draw: st.DrawFn) -> dict[str, str]:
    files = dict(draw(st.lists(java_files(), min_size=1, max_size=3)))
    if draw(st.booleans()):
        files["config/app.yml"] = "server:\n  port: 8080\nname: orders\n"
    if draw(st.booleans()):
        files["build.gradle"] = "plugins {\n    id 'java'\n}\n"
    return files


@st.composite
def snapshot_pairs(
    draw: st.DrawFn,
) -> tuple[tuple[str, str, dict[str, str]], tuple[str, str, dict[str, str]]]:
    repo_a, sha_a = draw(st.sampled_from(REPOS)), draw(st.sampled_from(SHAS))
    repo_b, sha_b = draw(st.sampled_from(REPOS)), draw(st.sampled_from(SHAS))
    if (repo_a, sha_a) == (repo_b, sha_b):
        sha_b = SHAS[(SHAS.index(sha_b) + 1) % len(SHAS)]
    tree_a = draw(trees())
    tree_b = tree_a if draw(st.booleans()) else draw(trees())
    return (repo_a, sha_a, tree_a), (repo_b, sha_b, tree_b)


# --- Helpers ----------------------------------------------------------------------------------
def _materialize(root: Path, tree: dict[str, str]) -> Path:
    base = root / f"snap{next(_counter)}"
    for rel, content in tree.items():
        target = base / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return base


def _assert_scoped(hits: list[CodeHit], repository: str, sha: str) -> None:
    for hit in hits:
        assert hit.metadata.repository == repository
        assert hit.metadata.commit_sha == sha


@settings(max_examples=100, deadline=None, derandomize=True)
@given(pair=snapshot_pairs())
def test_scoped_queries_return_only_the_queried_snapshot(
    workspace: tuple[Path, CodeIndex],
    pair: tuple[tuple[str, str, dict[str, str]], tuple[str, str, dict[str, str]]],
) -> None:
    root, index = workspace
    embedder = FakeEmbedder()
    indexer = CodeIndexer(index, embedder)
    snapshots = list(pair)

    for repo, sha, tree in snapshots:
        index.drop(repo, sha)  # earlier examples may have stored other content under this key
        source = LocalDirectorySource(RepositoryRef.parse(repo), sha, _materialize(root, tree))
        assert indexer.ensure_index(source).built is True

    (repo_a, sha_a, _), (repo_b, sha_b, _) = snapshots
    assert collection_name(repo_a, sha_a) != collection_name(repo_b, sha_b)

    for (repo, sha, _), (other_repo, other_sha, _) in (snapshots, snapshots[::-1]):
        own = index.stored_chunks(repo, sha)
        foreign = index.stored_chunks(other_repo, other_sha)
        assert own
        assert foreign
        _assert_scoped(own, repo, sha)

        # Exact text of a chunk of the other snapshot: a perfect match across snapshots.
        texts = [chunk.text for chunk in foreign] + [chunk.text for chunk in own[:1]]
        filters: list[dict[str, object] | None] = [
            None,
            {"is_test": False},
            {"is_test": True},
            {"repository": other_repo},
            {"commit_sha": other_sha},
        ]
        for text in texts:
            vector = embedder.embed_batch([text])[0]
            for where in filters:
                hits = index.query(
                    repo,
                    sha,
                    vector,
                    embedding_model=embedder.model_name,
                    where=where,
                    limit=50,
                )
                _assert_scoped(hits, repo, sha)
                if where is None:
                    assert hits  # an unfiltered query on a non-empty index finds something
                    assert {h.chunk_id for h in hits} <= {c.chunk_id for c in own}

        # Exact lookups keyed by the other snapshot's paths, classes and methods.
        for chunk in foreign:
            meta = chunk.metadata
            lookups = [{"path": meta.path}]
            if meta.class_name:
                lookups.append({"class_name": meta.class_name})
            if meta.method_name:
                lookups.append({"method_name": meta.method_name})
            for keys in lookups:
                _assert_scoped(index.get(repo, sha, limit=50, **keys), repo, sha)  # type: ignore[arg-type]
