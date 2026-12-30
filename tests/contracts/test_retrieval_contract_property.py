"""Property 11: retrieval contract invariants (task 2.10).

Feature: buildsage-requirements, Property 11: Retrieval contract invariants

The suite runs against every factory in ``retriever_registry`` (both stubs now, the real
retrievers later) with at least 100 generated examples each.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from buildsage.contracts.enums import RetrievalStatus
from buildsage.contracts.retrieval import (
    CodeResultMetadata,
    KnowledgeResultMetadata,
    RetrievalResponse,
    Retriever,
)
from buildsage.contracts.testing.fake_embedder import FakeEmbedder, relevance_from_cosine
from buildsage.contracts.testing.stub_retrievers import entry_matches_filters
from tests.contracts.retrieval_strategies import RetrievalCase
from tests.contracts.retriever_registry import RetrieverRegistration, registered

EPSILON = 1e-6
REGISTRATIONS = registered()


def _ids(registration: RetrieverRegistration) -> str:
    return registration.name


def check_contract_invariants(
    registration: RetrieverRegistration, case: RetrievalCase, response: RetrievalResponse
) -> None:
    """Assert every Property 11 invariant on ``response``."""
    query = case.query
    embedder = FakeEmbedder()
    entries = {e.entry_id: e for e in case.corpus}
    assert response.status is not RetrievalStatus.ERROR, response.error
    assert response.query_echo == query
    assert response.embedding_model
    assert response.index_version
    assert response.thresholds_applied.top_k == query.top_k

    results = response.results
    # At most k results, sorted by non-increasing relevance, ranked 1..n.
    assert len(results) <= query.top_k
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert all(a.relevance >= b.relevance for a, b in pairwise(results))

    tau = query.min_relevance if query.min_relevance is not None else case.tau_rel
    for result in results:
        entry = entries[result.result_id]
        # A reference is always present, and the source-specific fields match the source type.
        assert result.evidence_ref is not None
        assert entry.evidence_ref is not None
        assert result.source_type is registration.source_type
        assert result.metadata.kind == registration.source_type.value
        assert isinstance(result.metadata, CodeResultMetadata | KnowledgeResultMetadata)
        # Every result reaches the threshold and satisfies the filter.
        if tau is not None:
            assert result.relevance >= tau
        assert entry_matches_filters(entry, query.filters)

    # Status: no_relevant_results exactly when nothing is returned.
    assert (response.status is RetrievalStatus.NO_RELEVANT_RESULTS) == (not results)
    if response.status is RetrievalStatus.LOW_CONFIDENCE:
        assert case.tau_conf is not None
        assert results[0].relevance < max(case.tau_conf, tau or 0.0) + EPSILON

    # Candidates without a reference are omitted and counted.
    refless = {e.entry_id for e in case.corpus if e.evidence_ref is None}
    assert not refless & {r.result_id for r in results}
    assert 0 <= response.omitted_without_reference <= len(refless)
    if not refless:
        assert response.omitted_without_reference == 0

    # Completeness: results are the best eligible candidates, and nothing eligible is skipped.
    query_vec = embedder.embed_batch([query.text])[0]
    eligible = {
        e.entry_id: relevance_from_cosine(query_vec, embedder.embed_batch([e.content])[0])
        for e in case.corpus
        if e.evidence_ref is not None and entry_matches_filters(e, query.filters)
    }
    reachable = {i: r for i, r in eligible.items() if tau is None or r >= tau - EPSILON}
    if not reachable:
        assert not results
    returned = {r.result_id for r in results}
    surely_reachable = {i: r for i, r in eligible.items() if tau is None or r >= tau + EPSILON}
    if surely_reachable:
        assert results, "an eligible candidate reached the threshold but nothing was returned"
    if len(results) < query.top_k:
        assert set(surely_reachable) <= returned
    for entry_id, relevance in reachable.items():
        if entry_id not in returned and results:
            assert relevance <= results[-1].relevance + EPSILON


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=_ids)
def test_registry_contains_both_stubs(registration: RetrieverRegistration) -> None:
    assert registration.name


def test_both_stubs_are_registered() -> None:
    names = {r.name for r in REGISTRATIONS}
    assert {"stub_code", "stub_knowledge"} <= names


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=_ids)
def test_factories_build_objects_that_satisfy_the_retriever_protocol(
    registration: RetrieverRegistration,
) -> None:
    retriever = registration.factory(
        corpus=(), embedder=FakeEmbedder(), tau_rel=None, tau_conf=None
    )
    assert isinstance(retriever, Retriever)
