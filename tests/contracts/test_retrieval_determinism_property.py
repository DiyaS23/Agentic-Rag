"""Property 12: retrieval determinism (task 2.11).

Feature: buildsage-requirements, Property 12: Retrieval determinism

Running the same query twice gives identical ranked results, for every registered retriever, over
at least 100 generated examples.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from tests.contracts.retrieval_strategies import cases_for
from tests.contracts.retriever_registry import RetrieverRegistration, registered

REGISTRATIONS = registered()


def _ids(registration: RetrieverRegistration) -> str:
    return registration.name


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=_ids)
@settings(max_examples=150)
@given(data=st.data())
def test_same_query_gives_identical_ranked_results(
    registration: RetrieverRegistration, data: st.DataObject
) -> None:
    case = data.draw(cases_for(registration.source_type))
    retriever = registration.factory(
        corpus=case.corpus, embedder=FakeEmbedder(), tau_rel=case.tau_rel, tau_conf=case.tau_conf
    )
    first = retriever.retrieve(case.query)
    second = retriever.retrieve(case.query)
    assert first == second
    assert [(r.result_id, r.rank, r.relevance) for r in first.results] == [
        (r.result_id, r.rank, r.relevance) for r in second.results
    ]


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=_ids)
@settings(max_examples=100)
@given(data=st.data())
def test_a_fresh_retriever_over_the_same_corpus_gives_the_same_results(
    registration: RetrieverRegistration, data: st.DataObject
) -> None:
    case = data.draw(cases_for(registration.source_type))

    def build() -> list[tuple[str, int, float]]:
        retriever = registration.factory(
            corpus=case.corpus,
            embedder=FakeEmbedder(),
            tau_rel=case.tau_rel,
            tau_conf=case.tau_conf,
        )
        response = retriever.retrieve(case.query)
        return [(r.result_id, r.rank, r.relevance) for r in response.results]

    assert build() == build()


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=_ids)
@settings(max_examples=100)
@given(data=st.data())
def test_corpus_order_does_not_change_the_ranking(
    registration: RetrieverRegistration, data: st.DataObject
) -> None:
    """Ties are broken by ``result_id``, so input order must not matter."""
    case = data.draw(cases_for(registration.source_type))

    def ranked(corpus: tuple[object, ...]) -> list[str]:
        retriever = registration.factory(
            corpus=corpus,  # type: ignore[arg-type]
            embedder=FakeEmbedder(),
            tau_rel=case.tau_rel,
            tau_conf=case.tau_conf,
        )
        return [r.result_id for r in retriever.retrieve(case.query).results]

    assert ranked(case.corpus) == ranked(tuple(reversed(case.corpus)))
