"""Task 10.1: the Code-Aware RAG semantic retriever (``buildsage.contracts.retrieval.Retriever``).

Behavior (FR-07, FR-10):

* **Scope.** An index holds one (repository, commit SHA) snapshot per collection. The query must
  name both in ``CodeFilters.repository`` and ``CodeFilters.commit_sha``. Without them the answer is
  an ``error`` (``retrieval.scope_required``): the retriever never guesses a snapshot and never
  searches across snapshots. Another repository or SHA can never appear in a response.
* **Relevance** is ``1 - cosine distance`` clipped to [0, 1] (computed by ``CodeIndex.query``). A
  result below ``tau_rel`` is dropped. ``tau_rel`` is the query's ``min_relevance`` if set, else the
  configured value. No numeric default exists (OD-11); with no threshold nothing is dropped by
  relevance and the status is never ``low_confidence``. The production factory refuses to build
  without ``tau_rel``.
* **Status.** ``no_relevant_results`` when nothing remains, ``low_confidence`` when results remain
  but the best is below ``tau_conf``, else ``success``. ``error`` carries an ``ErrorInfo``.
* **Filters.** ``is_test`` and ``chunk_kinds`` become a ChromaDB ``where`` clause. ``path_prefix``
  cannot (ChromaDB has no prefix operator), so it is applied in Python after the search. For that
  reason the search always asks the index for *every* chunk of the snapshot (``chunk_count``),
  ranks them here and cuts at ``top_k`` last. This is deterministic, independent of the vector
  index internals, and makes ``omitted_without_reference`` count all eligible candidates, as the
  contract requires. The cost is acceptable for per-commit indexes of one repository.
* **Ranking** is by relevance descending, ties broken by ``result_id`` (the chunk ID), as the
  contract says. The same query on the same index gives the same response.
* **A chunk without a usable reference** (a ``CodeRef`` cannot be built from its metadata) is
  omitted and counted in ``omitted_without_reference``.
* **Errors are values.** A missing, incomplete, empty or corrupt index, a model mismatch, or an
  unavailable embedder returns status ``error``. The retriever never invents results.


Exact lookup (task 10.2, FR-12.1, FR-12.8): :meth:`CodeRetriever.lookup` implements the
``buildsage.contracts.protocols.CodeLookup`` protocol, which the Code Retrieval Component
(15.1) calls. It uses metadata filters only (``CodeIndex.get``), never the embedder.
* **Scope.** ``CodeLookupQuery`` carries repository and commit SHA, so a lookup is always scoped
  to one snapshot. Nothing from another snapshot can appear.
* **Results** have relevance ``1.0``. The contract has no ``match`` field on a result, so
  "exact" is expressed by relevance ``1.0`` and the response status. They are ordered by path,
  start line and chunk ID (``CodeIndex.get`` order), or most specific first when a line is given.
* **Line** (extension of the protocol method, keyword-only ``line``): only chunks whose range
  contains the line are returned, the narrowest range first (a method before its class), then
  by path, start line and chunk ID.
* **Class names.** The chunker stores qualified names (``Outer.Inner``). Accepted spellings:
  ``Outer.Inner``, ``Outer$Inner``, the simple name ``Inner`` (matches any chunk whose qualified
  name is ``Inner`` or ends with ``.Inner``), and a Java binary name from a stack frame
  (``com.acme.orders.OrderService``, ``com.acme.Outer$Inner``). Leading segments that start with a
  lower-case letter are the package. When a package is given, only chunks in the directory that
  ends with the package path match (``.../com/acme/orders/``), so same-named classes of other
  packages are not returned. Anonymous segments (``Outer$1``) and proxy suffixes
  (``$$Enhancer...``) are dropped, so ``Outer$1`` means ``Outer``.
* **Method names.** ``lambda$name$0`` means ``name``; ``<init>`` means the constructor of the
  class (the chunker names a constructor after its class); other synthetic names are ignored.
* **Not found** (no chunk matches, the line is outside every chunk, a library class) is status
  ``no_relevant_results`` with no results. Missing or corrupt index is status ``error``.
The retriever never executes or follows chunk content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from buildsage.code_rag.index import CodeHit, CodeIndex
from buildsage.common.errors import BuildSageError, EmbeddingUnavailableError, IndexCorruptedError
from buildsage.contracts.enums import RetrievalStatus, SourceType
from buildsage.contracts.evidence import CodeRef
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.protocols import CodeLookupQuery, Embedder
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    CodeFilters,
    RetrievalQuery,
    RetrievalResponse,
    RetrievalResult,
)

COMPONENT = "code_rag"

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class _ClassName:
    """A class name split into package directory and qualified name (``Outer.Inner``)."""

    package_dir: str | None
    qualified: str


def parse_class_name(name: str) -> _ClassName | None:
    """Split a class name (simple, qualified or binary) as described in the module docstring.

    Returns ``None`` when no class remains (for example a name made of package segments only).
    """
    text = name.split("$$", 1)[0].strip()
    segments = [s for s in text.replace("$", ".").split(".") if s]
    split = next((i for i, s in enumerate(segments) if not s[:1].islower()), len(segments))
    classes = [s for s in segments[split:] if not s.isdigit()]
    if not classes or not all(_IDENT.match(c) for c in classes):
        return None
    package = "/".join(segments[:split]) or None
    return _ClassName(package, ".".join(classes))


def normalize_method_name(name: str, class_name: _ClassName | None) -> str | None:
    """Map a stack-frame method name to the name the chunker stores, or ``None`` if unusable."""
    raw = name.split("(", 1)[0].strip()
    if raw.startswith("lambda$"):
        parts = raw.split("$")
        raw = parts[1] if len(parts) >= 3 else ""
    if raw == "<init>":
        return class_name.qualified.rsplit(".", 1)[-1] if class_name else None
    return raw if _IDENT.match(raw) else None


def build_where(filters: CodeFilters | None) -> dict[str, Any] | None:
    """Translate the metadata filters that ChromaDB can evaluate to a ``where`` clause.

    ``path_prefix``, ``repository`` and ``commit_sha`` are not part of it: the prefix is applied in
    Python, and the snapshot is selected by the index itself.
    """
    if filters is None:
        return None
    clauses: list[dict[str, Any]] = []
    if filters.is_test is not None:
        clauses.append({"is_test": filters.is_test})
    if filters.chunk_kinds:
        kinds = sorted(set(filters.chunk_kinds))
        clauses.append(
            {"chunk_kind": kinds[0]} if len(kinds) == 1 else {"chunk_kind": {"$in": kinds}}
        )
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _symbol(hit: CodeHit) -> str | None:
    meta = hit.metadata
    if meta.class_name and meta.method_name:
        return f"{meta.class_name}.{meta.method_name}"
    return meta.method_name or meta.class_name or None


class CodeRetriever:
    """Semantic retrieval over the code index.

    Args:
        index: The code index.
        embedder: Embeds queries. Must use the model the index was built with.
        tau_rel: Configured relevance threshold, or ``None`` for no threshold.
        tau_conf: Configured low-confidence threshold, or ``None``.
    """

    def __init__(
        self,
        index: CodeIndex,
        embedder: Embedder,
        *,
        tau_rel: float | None = None,
        tau_conf: float | None = None,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._tau_rel = tau_rel
        self._tau_conf = tau_conf

    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        """Run one query. See the module docstring."""
        tau_rel = query.min_relevance if query.min_relevance is not None else self._tau_rel
        tau_conf = self._tau_conf
        if tau_rel is not None and tau_conf is not None:
            tau_conf = max(tau_conf, tau_rel)
        applied = AppliedThresholds(top_k=query.top_k, tau_rel=tau_rel, tau_conf=tau_conf)

        filters = query.filters
        if filters is not None and not isinstance(filters, CodeFilters):
            return self._error(
                query,
                applied,
                "retrieval.invalid_filters",
                f"{filters.kind} filters sent to the code retriever",
            )
        if filters is None or filters.repository is None or filters.commit_sha is None:
            return self._error(
                query,
                applied,
                "retrieval.scope_required",
                "a code query needs filters.repository and filters.commit_sha",
            )
        repository, commit_sha = filters.repository, filters.commit_sha

        try:
            index_info = self._index.info(repository, commit_sha)
            try:
                vector = self._embedder.embed_batch([query.text])[0]
            except BuildSageError:
                raise
            except Exception as exc:
                msg = "the embedder failed"
                raise EmbeddingUnavailableError(msg) from exc
            hits = self._index.query(
                repository,
                commit_sha,
                vector,
                embedding_model=self._embedder.model_name,
                where=build_where(filters),
                limit=index_info.chunk_count,
            )
        except BuildSageError as exc:
            return self._error_from(query, applied, exc.to_error_info())

        prefix = filters.path_prefix
        eligible = [
            h
            for h in hits
            if (tau_rel is None or h.relevance >= tau_rel)
            and (not prefix or h.metadata.path.startswith(prefix))
        ]
        results: list[RetrievalResult] = []
        omitted = 0
        for hit in sorted(eligible, key=lambda h: (-h.relevance, h.chunk_id)):
            result = self._to_result(hit)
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

    def lookup(self, query: CodeLookupQuery, *, line: int | None = None) -> RetrievalResponse:
        """Exact lookup by class, method and path, optionally narrowed to a line.

        Implements ``CodeLookup``. See the module docstring for the matching rules. Keys that are
        set must all match. Never raises for expected conditions.

        Args:
            query: The lookup (scoped to one repository and commit).
            line: Optional 1-based line. Only chunks that contain it are returned.
        """
        echo = RetrievalQuery(
            text=_describe(query, line),
            top_k=query.top_k,
            filters=CodeFilters(repository=query.repository.full_name, commit_sha=query.commit_sha),
            purpose="exact lookup",
        )
        applied = AppliedThresholds(top_k=query.top_k)
        if line is not None and line < 1:
            return self._error(echo, applied, "retrieval.invalid_line", "line must be >= 1")
        repository, commit_sha = query.repository.full_name, query.commit_sha
        try:
            info = self._index.info(repository, commit_sha)
            hits = self._lookup_hits(query, line, info.chunk_count)
        except BuildSageError as exc:
            return self._error_from(echo, applied, exc.to_error_info())
        results: list[RetrievalResult] = []
        omitted = 0
        for hit in hits:
            result = self._to_result(hit)
            if result is None:
                omitted += 1
            elif len(results) < query.top_k:
                results.append(result)
        ranked = tuple(r.model_copy(update={"rank": i}) for i, r in enumerate(results, start=1))
        return RetrievalResponse(
            status=RetrievalStatus.SUCCESS if ranked else RetrievalStatus.NO_RELEVANT_RESULTS,
            results=ranked,
            query_echo=echo,
            embedding_model=info.embedding_model,
            index_version=info.index_version,
            thresholds_applied=applied,
            omitted_without_reference=omitted,
        )

    def _lookup_hits(
        self, query: CodeLookupQuery, line: int | None, chunk_count: int
    ) -> list[CodeHit]:
        repository, commit_sha = query.repository.full_name, query.commit_sha
        cls = parse_class_name(query.class_name) if query.class_name else None
        method = normalize_method_name(query.method_name, cls) if query.method_name else None
        if query.class_name and cls is None:
            return []  # an unusable class name must not widen the lookup
        keys: dict[str, str] = {}
        if cls:
            keys["class_name"] = cls.qualified
        if method:
            keys["method_name"] = method
        if query.path:
            keys["path"] = query.path
        if not keys:
            return []
        hits = self._index.get(repository, commit_sha, limit=chunk_count, **keys)
        if not hits and cls is not None and "." not in cls.qualified:
            hits = self._nested_by_simple_name(repository, commit_sha, cls, method, query.path)
        if cls is not None and cls.package_dir:
            suffix = cls.package_dir
            hits = [h for h in hits if _in_package(h.metadata.path, suffix)]
        if line is not None:
            hits = [h for h in hits if h.metadata.start_line <= line <= h.metadata.end_line]
            hits.sort(
                key=lambda h: (
                    h.metadata.end_line - h.metadata.start_line,
                    h.metadata.path,
                    h.metadata.start_line,
                    h.chunk_id,
                )
            )
        return hits

    def _nested_by_simple_name(
        self,
        repository: str,
        commit_sha: str,
        cls: _ClassName,
        method: str | None,
        path: str | None,
    ) -> list[CodeHit]:
        """Chunks of nested classes whose qualified name ends with the simple name."""
        tail = f".{cls.qualified}"
        try:
            stored = self._index.stored_chunks(repository, commit_sha)
        except BuildSageError:
            raise
        except Exception as exc:
            msg = "the code index could not be read"
            raise IndexCorruptedError(msg) from exc
        found = [
            h
            for h in stored
            if (h.metadata.class_name or "").endswith(tail)
            and (method is None or h.metadata.method_name == method)
            and (path is None or h.metadata.path == path)
        ]
        found.sort(key=lambda h: (h.metadata.path, h.metadata.start_line, h.chunk_id))
        return found

    @staticmethod
    def _to_result(hit: CodeHit) -> RetrievalResult | None:
        meta = hit.metadata
        try:
            reference = CodeRef(
                repository=meta.repository,
                commit_sha=meta.commit_sha,
                path=meta.path,
                start_line=meta.start_line,
                end_line=meta.end_line,
                symbol=_symbol(hit),
            )
            return RetrievalResult(
                result_id=hit.chunk_id,
                source_type=SourceType.CODE,
                content=hit.text,
                evidence_ref=reference,
                relevance=hit.relevance,
                rank=1,
                metadata=meta,
            )
        except ValidationError:
            return None

    @staticmethod
    def _error(
        query: RetrievalQuery, applied: AppliedThresholds, code: str, message: str
    ) -> RetrievalResponse:
        info = ErrorInfo(code=code, message=message, component=COMPONENT, retryable=False)
        return CodeRetriever._error_from(query, applied, info)

    @staticmethod
    def _error_from(
        query: RetrievalQuery, applied: AppliedThresholds, info: ErrorInfo
    ) -> RetrievalResponse:
        return RetrievalResponse(
            status=RetrievalStatus.ERROR,
            query_echo=query,
            thresholds_applied=applied,
            error=info,
        )


def _in_package(path: str, package_dir: str) -> bool:
    directory = path.rpartition("/")[0]
    return directory == package_dir or directory.endswith(f"/{package_dir}")


def _describe(query: CodeLookupQuery, line: int | None) -> str:
    parts = [
        f"{key}={value}"
        for key, value in (
            ("class", query.class_name),
            ("method", query.method_name),
            ("path", query.path),
            ("line", line),
        )
        if value
    ]
    return "exact lookup " + " ".join(parts)
