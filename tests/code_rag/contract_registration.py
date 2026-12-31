"""Developer A registers the real Code-Aware RAG retriever with the shared contract suites (10.3).

Owner: Developer A. Nothing in ``tests/contracts`` needs to change.

TEST-ONLY. This module only feeds the shared contract test suites (properties 11 and 12, integration
point I-1). The application does not load it. Production registration is
``src/buildsage/code_rag/registration.py``.

The factory builds a real ``CodeIndex`` (ChromaDB, in a temporary directory) from the given
corpus entries and the given ``FakeEmbedder``, and returns the real ``CodeRetriever`` behind a
small scoping adapter:

* One chunk per entry, with ``chunk_id == entry_id`` so that ``result_id == entry_id``. The records
  are built directly, because the suites define entries, not source files.
* The real retriever requires ``filters.repository`` and ``filters.commit_sha``
  (``retrieval.scope_required``). The shared suites never set them, and never test scoping, so the
  adapter adds the corpus snapshot's repository and SHA when they are absent. The response echoes
  the caller's original query.
* An entry without a reference is stored with a class and method name whose joined symbol is too
  long for a ``CodeRef``. The real retriever then omits and counts it, as it does for any chunk
  whose reference cannot be built.
* The real retriever treats an empty index as an error, while the suites also generate empty
  corpora and expect "no relevant results". For an empty corpus the index holds one inert chunk, and
  the adapter reports its results as none. The empty-index error is tested elsewhere.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from buildsage.code_rag.config import CodeRagConfig
from buildsage.code_rag.index import CodeIndex
from buildsage.code_rag.metadata import ChunkRecord
from buildsage.code_rag.retriever import CodeRetriever
from buildsage.contracts.enums import RetrievalStatus, SourceType
from buildsage.contracts.evidence import CodeRef
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.retrieval import (
    CodeFilters,
    CodeResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    Retriever,
)
from buildsage.contracts.testing.stub_retrievers import CorpusEntry
from tests.contracts.retriever_registry import register_retriever_factory

DEFAULT_REPOSITORY = "acme/order-service"
DEFAULT_COMMIT_SHA = "a1b2c3d4e5f6"
_LONG_NAME = "N" * 300  # "N...N.N...N" is 601 characters, over the 512 of CodeRef.symbol
_STORE: list[Path] = []
_INDEXES: list[CodeIndex] = []


def shared_store_directory() -> Path:
    """One temporary store directory per test process, removed at exit."""
    if not _STORE:
        directory = Path(tempfile.mkdtemp(prefix="code-contract-"))
        atexit.register(shutil.rmtree, directory, ignore_errors=True)
        _STORE.append(directory)
    return _STORE[0]


def shared_index() -> CodeIndex:
    """One ``CodeIndex`` per test process. Each build replaces the snapshot's earlier index."""
    if not _INDEXES:
        _INDEXES.append(CodeIndex(shared_store_directory(), CodeRagConfig()))
        atexit.register(_INDEXES[0].close)
    return _INDEXES[0]


def entry_to_record(entry: CorpusEntry, embedding_model: str, index_version: str) -> ChunkRecord:
    """The index record of one stub corpus entry (one chunk per entry)."""
    meta = entry.metadata
    assert isinstance(meta, CodeResultMetadata)
    ref = entry.evidence_ref
    if isinstance(ref, CodeRef):
        code_ref = ref
    else:
        code_ref = CodeRef(
            repository=meta.repository,
            commit_sha=meta.commit_sha,
            path=meta.path,
            start_line=meta.start_line,
            end_line=meta.end_line,
        )
    if ref is None:
        meta = meta.model_copy(update={"class_name": _LONG_NAME, "method_name": _LONG_NAME})
    return ChunkRecord(
        chunk_id=entry.entry_id,
        text=entry.content,
        embedding_text=entry.content,  # the suite defines relevance on the content alone
        metadata=meta,
        code_ref=code_ref,
        embedding_model=embedding_model,
        index_version=index_version,
    )


def _inert_entry(repository: str, commit_sha: str) -> CorpusEntry:
    return CorpusEntry(
        entry_id="inert",
        content="inert",
        evidence_ref=None,
        metadata=CodeResultMetadata(
            chunk_id="inert",
            repository=repository,
            commit_sha=commit_sha,
            path="inert/Inert.java",
            chunk_kind="method",
            start_line=1,
            end_line=1,
            is_test=False,
        ),
    )


class ScopingCodeRetriever:
    """Test-only adapter: adds the corpus snapshot to queries that carry no scope."""

    def __init__(
        self, inner: CodeRetriever, repository: str, commit_sha: str, *, empty: bool
    ) -> None:
        self._inner = inner
        self._repository = repository
        self._commit_sha = commit_sha
        self._empty = empty

    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        filters = query.filters
        scoped = query
        if filters is None or isinstance(filters, CodeFilters):
            base = filters or CodeFilters()
            scoped = query.model_copy(
                update={
                    "filters": base.model_copy(
                        update={
                            "repository": base.repository or self._repository,
                            "commit_sha": base.commit_sha or self._commit_sha,
                        }
                    )
                }
            )
        response = self._inner.retrieve(scoped)
        update: dict[str, object] = {"query_echo": query}
        if self._empty and response.status is not RetrievalStatus.ERROR:
            update.update(
                status=RetrievalStatus.NO_RELEVANT_RESULTS, results=(), omitted_without_reference=0
            )
        return response.model_copy(update=update)


def real_code_retriever(
    *,
    corpus: Sequence[CorpusEntry],
    embedder: Embedder,
    tau_rel: float | None,
    tau_conf: float | None,
) -> Retriever:
    """Factory for the shared suites: a real ``CodeRetriever`` over ``corpus``."""
    index = shared_index()
    repository, commit_sha = DEFAULT_REPOSITORY, DEFAULT_COMMIT_SHA
    if corpus:
        first = corpus[0].metadata
        assert isinstance(first, CodeResultMetadata)
        repository, commit_sha = first.repository, first.commit_sha
    entries = list(corpus) or [_inert_entry(repository, commit_sha)]
    records = [entry_to_record(e, embedder.model_name, index.config.index_version) for e in entries]
    index.build(repository, commit_sha, records, embedder)
    retriever = CodeRetriever(index, embedder, tau_rel=tau_rel, tau_conf=tau_conf)
    return ScopingCodeRetriever(retriever, repository, commit_sha, empty=not corpus)


register_retriever_factory("code_rag.real", SourceType.CODE, real_code_retriever)
