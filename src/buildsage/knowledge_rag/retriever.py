"""Task 13.1: the Knowledge RAG retriever (implements ``buildsage.contracts.retrieval.Retriever``).

Behavior (FR-09, FR-10):

* **Relevance** is ``1 - cosine distance`` clipped to [0, 1]. A result below ``tau_rel`` is dropped
  and never becomes evidence. ``tau_rel`` is the query's ``min_relevance`` if set, else the
  configured value. **No numeric default exists** (OD-11). With no threshold at all, nothing is
  filtered by relevance and the status can never be ``low_confidence``. The production factory in
  ``registration.py`` refuses to build a retriever without ``tau_rel``.
* **Status.** ``no_relevant_results`` when nothing remains, ``low_confidence`` when results remain
  but the best one is below ``tau_conf``, else ``success``. ``error`` carries an ``ErrorInfo``.
* **Ranking** is by relevance, descending, with ties broken by chunk ID, so the same query on the
  same index gives the same ranking (FR-09.9). All matching chunks are ranked in Python, because
  the corpus is small and this makes the order independent of the vector index internals.
* **No merging.** Every chunk is its own result with its own ``KnowledgeRef`` (document ID, section
  path, version). Documents that disagree stay separate (FR-09.7).
* **A chunk without a usable reference** (no document ID, or unreadable metadata) is omitted and
  counted in ``omitted_without_reference``.
* **Filters.** Categories and document types (the contract's ``KnowledgeFilters``). Deprecated
  documents are excluded unless ``include_deprecated`` is set, because the shared filter type has
  no deprecated field.
* **Errors are values.** A missing, empty, unfinished or mismatched index, or an unavailable
  embedder, returns status ``error``. The retriever never invents results.

The retriever never executes or follows document content.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from buildsage.common.errors import BuildSageError, IndexCorruptedError
from buildsage.contracts.enums import FailureCategory, RetrievalStatus, SourceType
from buildsage.contracts.evidence import KnowledgeRef
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    KnowledgeFilters,
    KnowledgeResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    RetrievalResult,
)
from buildsage.knowledge_rag.index import KnowledgeIndex, QueryHit
from buildsage.knowledge_rag.metadata import category_key


def build_where(
    filters: KnowledgeFilters | None, *, include_deprecated: bool
) -> dict[str, Any] | None:
    """Translate the contract filters to a ChromaDB ``where`` clause."""
    clauses: list[dict[str, Any]] = []
    if not include_deprecated:
        clauses.append({"status": "active"})
    if filters is not None and filters.categories:
        flags = [{category_key(c): True} for c in filters.categories]
        clauses.append(flags[0] if len(flags) == 1 else {"$or": flags})
    if filters is not None and filters.doc_types:
        types = list(filters.doc_types)
        clauses.append({"doc_type": types[0]} if len(types) == 1 else {"doc_type": {"$in": types}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _category_of(
    metadata: dict[str, Any], filters: KnowledgeFilters | None
) -> FailureCategory | None:
    """The category to report: the first one that matches the query filter, else the first."""
    values = [c for c in str(metadata.get("categories", "")).split(",") if c]
    categories = [FailureCategory(v) for v in values if v in FailureCategory._value2member_map_]
    if filters is not None and filters.categories:
        matching = [c for c in categories if c in filters.categories]
        if matching:
            return matching[0]
    return categories[0] if categories else None


class KnowledgeRetriever:
    """Semantic retrieval over the knowledge index.

    Args:
        index: The knowledge index.
        embedder: Embeds queries. Must use the model the index was built with.
        tau_rel: Configured relevance threshold, or ``None`` for no threshold.
        tau_conf: Configured low-confidence threshold, or ``None``.
        include_deprecated: Return deprecated documents too.
    """

    def __init__(
        self,
        index: KnowledgeIndex,
        embedder: Embedder,
        *,
        tau_rel: float | None = None,
        tau_conf: float | None = None,
        include_deprecated: bool = False,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._tau_rel = tau_rel
        self._tau_conf = tau_conf
        self._include_deprecated = include_deprecated

    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        """Run one query. See the module docstring."""
        tau_rel = query.min_relevance if query.min_relevance is not None else self._tau_rel
        tau_conf = self._tau_conf
        if tau_rel is not None and tau_conf is not None:
            tau_conf = max(tau_conf, tau_rel)
        applied = AppliedThresholds(top_k=query.top_k, tau_rel=tau_rel, tau_conf=tau_conf)

        if query.filters is not None and not isinstance(query.filters, KnowledgeFilters):
            info = ErrorInfo(
                code="retrieval.invalid_filters",
                message=f"{query.filters.kind} filters sent to the knowledge retriever",
                component="knowledge_rag",
                retryable=False,
            )
            return self._error(query, applied, info)
        filters = query.filters

        try:
            index_info = self._index.info()
            if index_info.embedding_model != self._embedder.model_name:
                msg = "the index was built with a different embedding model"
                raise IndexCorruptedError(msg, code="index.model_mismatch")
            vector = self._embedder.embed_batch([query.text])[0]
            hits = self._index.query(
                vector,
                where=build_where(filters, include_deprecated=self._include_deprecated),
                limit=index_info.chunk_count,
            )
        except BuildSageError as exc:
            return self._error(query, applied, exc.to_error_info())

        eligible = [h for h in hits if tau_rel is None or h.relevance >= tau_rel]
        results: list[RetrievalResult] = []
        omitted = 0
        for hit in sorted(eligible, key=lambda h: (-h.relevance, h.chunk_id)):
            result = self._to_result(hit, filters)
            if result is None:
                omitted += 1
            elif len(results) < query.top_k:
                results.append(result)
        ranked = tuple(r.model_copy(update={"rank": i}) for i, r in enumerate(results, start=1))

        if not ranked:
            status = RetrievalStatus.NO_RELEVANT_RESULTS
        elif tau_conf is not None and ranked[0].relevance < tau_conf:
            status = RetrievalStatus.LOW_CONFIDENCE
        else:
            status = RetrievalStatus.SUCCESS
        return RetrievalResponse(
            status=status,
            results=ranked,
            query_echo=query,
            embedding_model=index_info.embedding_model,
            index_version=index_info.index_version,
            thresholds_applied=applied,
            omitted_without_reference=omitted,
        )

    @staticmethod
    def _to_result(hit: QueryHit, filters: KnowledgeFilters | None) -> RetrievalResult | None:
        meta = dict(hit.metadata)
        doc_id = str(meta.get("doc_id", ""))
        if not doc_id:
            return None
        try:
            section = str(meta.get("section", "")) or None
            reference = KnowledgeRef(
                doc_id=doc_id, section=section, version=str(meta.get("version", "")) or None
            )
            metadata = KnowledgeResultMetadata(
                doc_id=doc_id,
                title=str(meta.get("title", "")) or None,
                category=_category_of(meta, filters),
                doc_type=meta["doc_type"],
                section=section,
                source=str(meta.get("source_path", "")) or None,
            )
            return RetrievalResult(
                result_id=hit.chunk_id,
                source_type=SourceType.KNOWLEDGE,
                content=hit.text,
                evidence_ref=reference,
                relevance=hit.relevance,
                rank=1,
                metadata=metadata,
            )
        except (KeyError, ValueError, ValidationError):
            return None

    @staticmethod
    def _error(
        query: RetrievalQuery, applied: AppliedThresholds, info: ErrorInfo
    ) -> RetrievalResponse:
        return RetrievalResponse(
            status=RetrievalStatus.ERROR,
            query_echo=query,
            thresholds_applied=applied,
            error=info,
        )
