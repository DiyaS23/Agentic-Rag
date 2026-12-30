"""Stub retrievers for both RAG systems.

Each stub holds a small in-memory corpus and ranks it with ``FakeEmbedder``. Both satisfy the full
retrieval contract, so each developer can test against the other side's interface, and the shared
contract suites can run against them until the real retrievers are registered.

Scripted mode: pass ``scripted_responses`` to return fixed responses in order. The last one repeats.
Error mode: pass ``error`` to always answer with status ``error`` (for example "index unavailable").

An empty corpus gives ``no_relevant_results``. The real retrievers must instead report a missing,
corrupt or empty index as status ``error``. Stubs model the happy path of retrieval itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from pydantic import Field

from buildsage.common.errors import BuildSageError
from buildsage.contracts.base import ContractModel, NonEmptyStr
from buildsage.contracts.enums import RetrievalStatus, SourceType
from buildsage.contracts.evidence import EvidenceReference
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.protocols import (
    CodeLookupQuery,
    Embedder,
    IndexBuildResult,
    SourceProvider,
)
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    CodeFilters,
    CodeResultMetadata,
    KnowledgeFilters,
    KnowledgeResultMetadata,
    ResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    RetrievalResult,
)
from buildsage.contracts.testing.fake_embedder import FakeEmbedder, relevance_from_cosine

DEFAULT_INDEX_VERSION: Final = "stub-index-1"


class CorpusEntry(ContractModel):
    """One candidate chunk in a stub corpus.

    ``evidence_ref`` may be ``None`` to model a chunk that lost its reference. The stub omits such
    chunks from results and counts them in ``omitted_without_reference``.
    """

    entry_id: NonEmptyStr = Field(max_length=256)
    content: NonEmptyStr = Field(max_length=100_000)
    evidence_ref: EvidenceReference | None = None
    metadata: ResultMetadata

    @property
    def source_type(self) -> SourceType:
        """``code`` or ``knowledge``, from the metadata kind."""
        return SourceType(self.metadata.kind)


def _matches_code_filters(metadata: CodeResultMetadata, filters: CodeFilters) -> bool:
    if filters.is_test is not None and metadata.is_test is not filters.is_test:
        return False
    if filters.chunk_kinds and metadata.chunk_kind not in filters.chunk_kinds:
        return False
    if filters.path_prefix is not None and not metadata.path.startswith(filters.path_prefix):
        return False
    if filters.repository is not None and metadata.repository != filters.repository:
        return False
    return filters.commit_sha is None or metadata.commit_sha == filters.commit_sha


def _matches_knowledge_filters(
    metadata: KnowledgeResultMetadata, filters: KnowledgeFilters
) -> bool:
    if filters.categories and metadata.category not in filters.categories:
        return False
    return not filters.doc_types or metadata.doc_type in filters.doc_types


def entry_matches_filters(
    entry: CorpusEntry, filters: CodeFilters | KnowledgeFilters | None
) -> bool:
    """Whether ``entry`` satisfies ``filters``. Used by the stubs and by the shared test suites."""
    if filters is None:
        return True
    if isinstance(filters, CodeFilters) and isinstance(entry.metadata, CodeResultMetadata):
        return _matches_code_filters(entry.metadata, filters)
    if isinstance(filters, KnowledgeFilters) and isinstance(
        entry.metadata, KnowledgeResultMetadata
    ):
        return _matches_knowledge_filters(entry.metadata, filters)
    return False


class _StubRetriever:
    """Shared implementation of the two stubs."""

    source_type: SourceType

    def __init__(
        self,
        corpus: Sequence[CorpusEntry] = (),
        *,
        embedder: Embedder | None = None,
        tau_rel: float | None = None,
        tau_conf: float | None = None,
        index_version: str = DEFAULT_INDEX_VERSION,
        scripted_responses: Sequence[RetrievalResponse] = (),
        error: ErrorInfo | BuildSageError | None = None,
    ) -> None:
        wrong = [e.entry_id for e in corpus if e.source_type is not self.source_type]
        if wrong:
            msg = f"entries do not match source type {self.source_type.value}: {wrong}"
            raise ValueError(msg)
        self.corpus = tuple(corpus)
        self.embedder: Embedder = embedder if embedder is not None else FakeEmbedder()
        self.tau_rel = tau_rel
        self.tau_conf = tau_conf
        self.index_version = index_version
        self._scripted = tuple(scripted_responses)
        self._error = error.to_error_info() if isinstance(error, BuildSageError) else error
        self.queries: list[RetrievalQuery] = []
        self._vectors: dict[str, list[float]] = {}

    # ------------------------------------------------------------------------------ retrieve
    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        """Answer one query. See the module docstring for the modes."""
        self.queries.append(query)
        if self._scripted:
            return self._scripted[min(len(self.queries), len(self._scripted)) - 1]
        tau_rel = query.min_relevance if query.min_relevance is not None else self.tau_rel
        tau_conf = self.tau_conf
        if tau_rel is not None and tau_conf is not None:
            tau_conf = max(tau_conf, tau_rel)
        applied = AppliedThresholds(top_k=query.top_k, tau_rel=tau_rel, tau_conf=tau_conf)
        if self._error is not None:
            return self._error_response(query, applied, self._error)
        if query.filters is not None and query.filters.kind != self.source_type.value:
            info = ErrorInfo(
                code="retrieval.invalid_filters",
                message=(
                    f"{query.filters.kind} filters sent to a {self.source_type.value} retriever"
                ),
                component="retrieval",
                retryable=False,
            )
            return self._error_response(query, applied, info)

        query_vector = self.embedder.embed_batch([query.text])[0]
        scored: list[tuple[float, CorpusEntry]] = []
        for entry in self.corpus:
            if not entry_matches_filters(entry, query.filters):
                continue
            relevance = relevance_from_cosine(query_vector, self._vector(entry))
            if tau_rel is None or relevance >= tau_rel:
                scored.append((relevance, entry))
        referenced = [(r, e) for r, e in scored if e.evidence_ref is not None]
        omitted = len(scored) - len(referenced)
        referenced.sort(key=lambda pair: (-pair[0], pair[1].entry_id))
        top = referenced[: query.top_k]
        results = tuple(
            self._result(entry, relevance, rank) for rank, (relevance, entry) in enumerate(top, 1)
        )
        return self._response(query, applied, results, omitted)

    # ------------------------------------------------------------------------------ helpers
    def _vector(self, entry: CorpusEntry) -> list[float]:
        if entry.entry_id not in self._vectors:
            self._vectors[entry.entry_id] = self.embedder.embed_batch([entry.content])[0]
        return self._vectors[entry.entry_id]

    def _result(self, entry: CorpusEntry, relevance: float, rank: int) -> RetrievalResult:
        assert entry.evidence_ref is not None
        return RetrievalResult(
            result_id=entry.entry_id,
            source_type=self.source_type,
            content=entry.content,
            evidence_ref=entry.evidence_ref,
            relevance=relevance,
            rank=rank,
            metadata=entry.metadata,
        )

    def _response(
        self,
        query: RetrievalQuery,
        applied: AppliedThresholds,
        results: tuple[RetrievalResult, ...],
        omitted: int,
    ) -> RetrievalResponse:
        if not results:
            status = RetrievalStatus.NO_RELEVANT_RESULTS
        elif applied.tau_conf is not None and results[0].relevance < applied.tau_conf:
            status = RetrievalStatus.LOW_CONFIDENCE
        else:
            status = RetrievalStatus.SUCCESS
        return RetrievalResponse(
            status=status,
            results=results,
            query_echo=query,
            embedding_model=self.embedder.model_name,
            index_version=self.index_version,
            thresholds_applied=applied,
            omitted_without_reference=omitted,
        )

    def _error_response(
        self, query: RetrievalQuery, applied: AppliedThresholds, info: ErrorInfo
    ) -> RetrievalResponse:
        return RetrievalResponse(
            status=RetrievalStatus.ERROR,
            query_echo=query,
            thresholds_applied=applied,
            error=info,
        )


class StubCodeRetriever(_StubRetriever):
    """Stub for Developer A's Code-Aware RAG: implements ``Retriever``, ``CodeLookup`` and
    ``CodeIndexer``.

    Developer B can use it without any of Developer A's code.
    """

    source_type = SourceType.CODE

    def lookup(self, query: CodeLookupQuery) -> RetrievalResponse:
        """Exact lookup by class, method or path in the corpus (relevance is always 1.0)."""
        text = " ".join(filter(None, (query.class_name, query.method_name, query.path)))
        echo = RetrievalQuery(
            text=text,
            top_k=query.top_k,
            filters=CodeFilters(repository=query.repository.full_name, commit_sha=query.commit_sha),
            purpose="symbol lookup",
        )
        applied = AppliedThresholds(top_k=query.top_k)
        if self._error is not None:
            return self._error_response(echo, applied, self._error)
        hits: list[CorpusEntry] = []
        for entry in self.corpus:
            meta = entry.metadata
            if not isinstance(meta, CodeResultMetadata):
                continue
            if meta.repository != query.repository.full_name or meta.commit_sha != query.commit_sha:
                continue
            if query.class_name and meta.class_name != query.class_name:
                continue
            if query.method_name and meta.method_name != query.method_name:
                continue
            if query.path and meta.path != query.path:
                continue
            hits.append(entry)
        referenced = sorted(
            (e for e in hits if e.evidence_ref is not None), key=lambda e: e.entry_id
        )
        results = tuple(
            self._result(entry, 1.0, rank)
            for rank, entry in enumerate(referenced[: query.top_k], 1)
        )
        return self._response(echo, applied, results, len(hits) - len(referenced))

    def ensure_index(self, source: SourceProvider) -> IndexBuildResult:
        """Report a complete index over the stub corpus. Nothing is built."""
        return IndexBuildResult(
            repository=source.repository,
            commit_sha=source.commit_sha,
            index_version=self.index_version,
            embedding_model=self.embedder.model_name,
            chunk_count=len(self.corpus),
            built=False,
        )


class StubKnowledgeRetriever(_StubRetriever):
    """Stub for Developer B's Knowledge RAG: implements ``Retriever``.

    Developer A can use it without any of Developer B's code.
    """

    source_type = SourceType.KNOWLEDGE
