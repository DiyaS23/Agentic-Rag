"""The shared retrieval contract implemented by both RAG systems (FR-10, OD-5).

One operation, ``Retriever.retrieve(RetrievalQuery) -> RetrievalResponse``. Code-Aware RAG
(Developer A) and Knowledge RAG (Developer B) both implement it, so agents and tests can use either
side or a stub without importing the other developer's code.

Invariants that every implementation must satisfy (checked by the model validators below and by the
shared property suites in ``tests/contracts``):

* A result always carries an evidence reference. A candidate without one is omitted and counted in
  ``omitted_without_reference``. The count covers candidates that passed the filters and the
  relevance threshold but had no reference, whatever their rank.
* Results are sorted by non-increasing relevance, with ties broken by ``result_id``. Ranks are
  ``1..n`` and ``n <= top_k``.
* Every result has ``relevance >= tau_rel`` when a threshold was applied. Returning nothing is a
  valid answer (``no_relevant_results``).
* ``low_confidence`` means at least one result reached ``tau_rel`` but the top result is below
  ``tau_conf``. No numeric threshold has a default here. Thresholds come from settings and
  evaluation (OD-11).
* Conflicting results stay separate. Nothing is merged.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Annotated, Literal, Protocol, Self, runtime_checkable

from pydantic import Field, model_validator

from buildsage.contracts.base import (
    CommitSha,
    ContractModel,
    LineNumber,
    NonEmptyStr,
    NonNegativeInt,
    RepositoryFullName,
    UnitFloat,
)
from buildsage.contracts.enums import FailureCategory, RetrievalStatus, SourceType
from buildsage.contracts.evidence import EvidenceReference, source_type_of
from buildsage.contracts.observability import ErrorInfo

KnowledgeDocType = Literal["doc", "incident"]
"""Knowledge corpus item types: a troubleshooting document or an incident record."""


class CodeFilters(ContractModel):
    """Metadata filters for a code query. Unset fields do not filter.

    Attributes:
        is_test: ``True`` for test code only, ``False`` for production code only.
        chunk_kinds: Allowed chunk kinds (for example ``method``, ``class``, ``config``).
        path_prefix: Repository-relative path prefix.
        repository: Restrict to one repository (index isolation).
        commit_sha: Restrict to one commit (index isolation).
    """

    kind: Literal["code"] = "code"
    is_test: bool | None = None
    chunk_kinds: tuple[NonEmptyStr, ...] = ()
    path_prefix: str | None = Field(default=None, max_length=1024)
    repository: RepositoryFullName | None = None
    commit_sha: CommitSha | None = None


class KnowledgeFilters(ContractModel):
    """Metadata filters for a knowledge query. Empty tuples do not filter.

    Attributes:
        categories: Allowed failure categories.
        doc_types: Allowed document types (``doc`` or ``incident``).
    """

    kind: Literal["knowledge"] = "knowledge"
    categories: tuple[FailureCategory, ...] = ()
    doc_types: tuple[KnowledgeDocType, ...] = ()


class RetrievalQuery(ContractModel):
    """A retrieval request.

    Attributes:
        text: Query text.
        top_k: Maximum number of results.
        min_relevance: Per-query override of the relevance threshold, 0 to 1. ``None`` uses the
            retriever's configured threshold.
        filters: Typed metadata filters for the target RAG, or ``None``.
        investigation_id: For log correlation.
        purpose: Short free-text reason, for log correlation.
    """

    text: NonEmptyStr = Field(max_length=8000)
    top_k: int = Field(default=5, ge=1, le=100)
    min_relevance: UnitFloat | None = None
    filters: Annotated[CodeFilters | KnowledgeFilters, Field(discriminator="kind")] | None = None
    investigation_id: str | None = Field(default=None, max_length=128)
    purpose: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _text_not_blank(self) -> Self:
        if not self.text.strip():
            msg = "text must not be blank"
            raise ValueError(msg)
        return self


class CodeResultMetadata(ContractModel):
    """Typed metadata of a code retrieval result."""

    kind: Literal["code"] = "code"
    chunk_id: NonEmptyStr = Field(max_length=256)
    repository: RepositoryFullName
    commit_sha: CommitSha
    path: NonEmptyStr = Field(max_length=1024)
    language: str | None = Field(default=None, max_length=64)
    chunk_kind: NonEmptyStr = Field(max_length=64)
    class_name: str | None = Field(default=None, max_length=512)
    method_name: str | None = Field(default=None, max_length=512)
    signature: str | None = Field(default=None, max_length=1024)
    start_line: LineNumber
    end_line: LineNumber
    is_test: bool

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end_line < self.start_line:
            msg = "end_line must be >= start_line"
            raise ValueError(msg)
        return self


class KnowledgeResultMetadata(ContractModel):
    """Typed metadata of a knowledge retrieval result."""

    kind: Literal["knowledge"] = "knowledge"
    doc_id: NonEmptyStr = Field(max_length=256)
    title: str | None = Field(default=None, max_length=512)
    category: FailureCategory | None = None
    doc_type: KnowledgeDocType
    section: str | None = Field(default=None, max_length=512)
    source: str | None = Field(default=None, max_length=512)


ResultMetadata = Annotated[
    CodeResultMetadata | KnowledgeResultMetadata, Field(discriminator="kind")
]


class RetrievalResult(ContractModel):
    """One retrieved item. It cannot exist without an evidence reference.

    Attributes:
        result_id: Stable identifier of the chunk.
        source_type: ``code`` or ``knowledge``.
        content: The retrieved text.
        evidence_ref: Pointer to the original source. Required.
        relevance: Retrieval relevance from 0 to 1 (higher is better). It is a similarity score,
            not a probability that the result is correct.
        rank: 1-based position in the response.
        metadata: Typed metadata that matches ``source_type``.
    """

    result_id: NonEmptyStr = Field(max_length=256)
    source_type: SourceType
    content: NonEmptyStr = Field(max_length=100_000)
    evidence_ref: EvidenceReference
    relevance: UnitFloat
    rank: int = Field(ge=1)
    metadata: ResultMetadata

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.source_type is SourceType.LOG:
            msg = "retrieval results are code or knowledge, never log"
            raise ValueError(msg)
        if source_type_of(self.evidence_ref) != self.source_type:
            msg = "evidence_ref kind does not match source_type"
            raise ValueError(msg)
        if self.metadata.kind != self.source_type.value:
            msg = "metadata kind does not match source_type"
            raise ValueError(msg)
        return self


class AppliedThresholds(ContractModel):
    """The limits a retriever actually applied to one query.

    Attributes:
        top_k: Maximum number of results.
        tau_rel: Relevance threshold, or ``None`` if none applied.
        tau_conf: Low-confidence threshold, or ``None`` if none applied.
    """

    top_k: int = Field(ge=1, le=100)
    tau_rel: UnitFloat | None = None
    tau_conf: UnitFloat | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.tau_rel is not None and self.tau_conf is not None and self.tau_conf < self.tau_rel:
            msg = "tau_conf must be >= tau_rel"
            raise ValueError(msg)
        return self


class RetrievalResponse(ContractModel):
    """The answer to one retrieval query.

    Attributes:
        status: ``success``, ``no_relevant_results``, ``low_confidence`` or ``error``.
        results: Ranked results. Empty unless the status is ``success`` or ``low_confidence``.
        query_echo: The query that produced this response.
        embedding_model: Embedding model of the index (required unless the status is ``error``).
        index_version: Version of the index (required unless the status is ``error``).
        thresholds_applied: The top-k and thresholds used.
        omitted_without_reference: Candidates dropped because they had no evidence reference.
        error: Typed error, present exactly when the status is ``error``.
    """

    status: RetrievalStatus
    results: tuple[RetrievalResult, ...] = ()
    query_echo: RetrievalQuery
    embedding_model: str | None = Field(default=None, max_length=256)
    index_version: str | None = Field(default=None, max_length=256)
    thresholds_applied: AppliedThresholds
    omitted_without_reference: NonNegativeInt = 0
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        is_error = self.status is RetrievalStatus.ERROR
        if is_error != (self.error is not None):
            msg = "error must be set exactly when status is 'error'"
            raise ValueError(msg)
        if self.status in {RetrievalStatus.ERROR, RetrievalStatus.NO_RELEVANT_RESULTS}:
            if self.results:
                msg = f"status '{self.status.value}' must have no results"
                raise ValueError(msg)
        elif not self.results:
            msg = f"status '{self.status.value}' needs at least one result"
            raise ValueError(msg)
        if not is_error and (self.embedding_model is None or self.index_version is None):
            msg = "embedding_model and index_version are required unless status is 'error'"
            raise ValueError(msg)
        self._check_results()
        return self

    def _check_results(self) -> None:
        results = self.results
        if len(results) > min(self.thresholds_applied.top_k, self.query_echo.top_k):
            msg = "more results than top_k"
            raise ValueError(msg)
        if len({r.result_id for r in results}) != len(results):
            msg = "duplicate result_id"
            raise ValueError(msg)
        if [r.rank for r in results] != list(range(1, len(results) + 1)):
            msg = "ranks must be 1..n in order"
            raise ValueError(msg)
        for earlier, later in pairwise(results):
            if later.relevance > earlier.relevance:
                msg = "results must be sorted by non-increasing relevance"
                raise ValueError(msg)
        tau_rel = self.thresholds_applied.tau_rel
        if tau_rel is not None and any(r.relevance < tau_rel for r in results):
            msg = "a result is below the applied relevance threshold"
            raise ValueError(msg)


@runtime_checkable
class Retriever(Protocol):
    """The one operation both RAG systems implement.

    Implementations must not raise for expected conditions such as an empty index or an
    unavailable embedding model. They return a response with status ``error`` and an
    :class:`ErrorInfo`. See the module docstring for the invariants.
    """

    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        """Run one query and return ranked, referenced results."""
        ...
