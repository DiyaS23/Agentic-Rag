"""Strategies for the shared retrieval contract suites: a corpus plus a query that targets it.

Content and queries draw from a small vocabulary so that the fake embedder gives non-trivial
overlap between queries and entries.
"""

from __future__ import annotations

from dataclasses import dataclass

from hypothesis import strategies as st
from hypothesis.strategies import DrawFn, SearchStrategy, composite

from buildsage.contracts.enums import FailureCategory, SourceType
from buildsage.contracts.retrieval import (
    CodeFilters,
    CodeResultMetadata,
    KnowledgeFilters,
    KnowledgeResultMetadata,
    RetrievalQuery,
)
from buildsage.contracts.testing.stub_retrievers import CorpusEntry
from tests.contracts import strategies as base

VOCABULARY = (
    "null",
    "pointer",
    "order",
    "service",
    "test",
    "docker",
    "build",
    "config",
    "env",
    "maven",
    "jar",
    "image",
    "token",
    "fails",
)
_PATHS = ("src/a/One.java", "src/a/Two.java", "src/b/Three.java", "test/a/OneTest.java")
_CHUNK_KINDS = ("method", "class", "test", "config")


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    """A corpus, a query, and the thresholds the retriever is configured with."""

    corpus: tuple[CorpusEntry, ...]
    query: RetrievalQuery
    tau_rel: float | None
    tau_conf: float | None


vocab_text = st.lists(st.sampled_from(VOCABULARY), min_size=1, max_size=5).map(" ".join)


@composite
def _corpus_entry(draw: DrawFn, source: SourceType, index: int) -> CorpusEntry:
    entry_id = f"entry-{index}"
    content = draw(vocab_text)
    has_ref = draw(st.integers(min_value=0, max_value=5)) > 0  # about one in six lacks a reference
    if source is SourceType.CODE:
        path = draw(st.sampled_from(_PATHS))
        start, end = draw(base.ordered_lines())
        ref = None
        if has_ref:
            ref = draw(base.code_refs()).model_copy(update={"path": path})
        meta = CodeResultMetadata(
            chunk_id=entry_id,
            repository="acme/order-service",
            commit_sha="a1b2c3d4e5f6",
            path=path,
            chunk_kind=draw(st.sampled_from(_CHUNK_KINDS)),
            start_line=start,
            end_line=end,
            is_test=path.startswith("test/"),
        )
        return CorpusEntry(entry_id=entry_id, content=content, evidence_ref=ref, metadata=meta)
    ref = draw(base.knowledge_refs) if has_ref else None
    kmeta = KnowledgeResultMetadata(
        doc_id=entry_id,
        category=draw(st.sampled_from(FailureCategory)),
        doc_type=draw(base.doc_type),
    )
    return CorpusEntry(entry_id=entry_id, content=content, evidence_ref=ref, metadata=kmeta)


code_filters = st.builds(
    CodeFilters,
    is_test=base.optional(st.booleans()),
    chunk_kinds=base.tuples_of(st.sampled_from(_CHUNK_KINDS)),
    path_prefix=base.optional(st.sampled_from(("src/", "src/a/", "test/", "nothing/"))),
)
knowledge_filters = st.builds(
    KnowledgeFilters,
    categories=base.tuples_of(st.sampled_from(FailureCategory)),
    doc_types=base.tuples_of(base.doc_type),
)


@composite
def retrieval_cases(draw: DrawFn, source: SourceType) -> RetrievalCase:
    """A corpus of up to 8 entries, a matching query, and optional thresholds."""
    size = draw(st.integers(min_value=0, max_value=8))
    corpus = tuple(draw(_corpus_entry(source, i)) for i in range(size))
    filters = draw(base.optional(code_filters if source is SourceType.CODE else knowledge_filters))
    tau_rel = draw(base.optional(st.floats(min_value=0.0, max_value=1.0)))
    tau_conf = (
        None
        if tau_rel is None
        else draw(base.optional(st.floats(min_value=tau_rel, max_value=1.0)))
    )
    query = RetrievalQuery(
        text=draw(vocab_text),
        top_k=draw(st.integers(min_value=1, max_value=6)),
        min_relevance=draw(base.optional(st.floats(min_value=0.0, max_value=1.0))),
        filters=filters,
    )
    return RetrievalCase(corpus, query, tau_rel, tau_conf)


def cases_for(source: SourceType) -> SearchStrategy[RetrievalCase]:
    """Strategy of retrieval cases for one corpus kind."""
    return retrieval_cases(source)
