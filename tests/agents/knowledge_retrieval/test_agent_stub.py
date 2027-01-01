"""Task 16.3: behaviour of the Knowledge Retrieval Agent with ``StubKnowledgeRetriever``.

The stub corpus is the real knowledge base (Developer B's own data). Inputs come from the 11.5
mocks. Scenarios: each category, conflicting documents, an empty result, low confidence and a
retriever error. No Developer A code is involved (the import-boundary test checks this package).
"""

from __future__ import annotations

import pytest

from buildsage.agents.knowledge_retrieval.agent import (
    DraftCauseGroup,
    KnowledgeDraft,
    KnowledgeRetrievalAgent,
)
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.enums import AgentStatus, FailureCategory, RetrievalStatus
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.testing.fake_llm import FakeLLMClient
from buildsage.contracts.testing.stub_retrievers import CorpusEntry, StubKnowledgeRetriever
from tests.agents.knowledge_retrieval.conftest import (
    CATEGORIES,
    load_mock,
    mock_input,
    wrap,
)

KB_CATEGORY_PREFIX = {
    FailureCategory.COMPILATION_BUILD: "KB-CB-",
    FailureCategory.UNIT_TEST: "KB-UT-",
    FailureCategory.MISSING_DEPENDENCY: "KB-MD-",
    FailureCategory.DOCKER_BUILD: "KB-DK-",
    FailureCategory.CONFIG_ENV: "KB-CE-",
}


def make_agent(
    retriever: StubKnowledgeRetriever, llm: FakeLLMClient | None = None
) -> KnowledgeRetrievalAgent:
    return KnowledgeRetrievalAgent(
        retriever, llm or FakeLLMClient(), PromptFramer(max_prompt_tokens=8000), clock=lambda: 0.0
    )


@pytest.mark.parametrize("category", CATEGORIES, ids=[c.value for c in CATEGORIES])
def test_each_category_returns_guides_and_incidents_of_that_category(
    category: FailureCategory, corpus: list[CorpusEntry]
) -> None:
    stub = StubKnowledgeRetriever(corpus)
    out, evidence = make_agent(stub).run_with_evidence(wrap(mock_input(category)))
    assert out.status is AgentStatus.OK, out.error
    assert out.payload is not None
    items = out.payload.items
    assert items, category
    assert {i.doc_type for i in items} == {"doc", "incident"}
    category_of = {e.metadata.doc_id: e.metadata.category for e in corpus}
    assert all(category_of[i.doc_id] is category for i in items)
    guides = [i.doc_id for i in items if i.doc_type == "doc"]
    # The category's own guides are found. Irrelevant documents tagged with the category
    # (KB-GEN-*) may also appear: relevance filtering is the retriever's job, not the agent's.
    assert any(d.startswith(KB_CATEGORY_PREFIX[category]) for d in guides)
    assert len(evidence) == len(items)
    for query in stub.queries:
        assert query.filters is not None
        assert query.filters.categories == (category,)


def test_the_reference_npe_case_finds_the_null_customer_incident(corpus: list[CorpusEntry]) -> None:
    out = make_agent(StubKnowledgeRetriever(corpus)).run(
        wrap(mock_input(FailureCategory.UNIT_TEST))
    )
    assert out.payload is not None
    expected = {i["doc_id"] for i in load_mock("knowledge_unit_test")["items"]}
    found = {i.doc_id for i in out.payload.items}
    assert expected & found, (expected, found)


def test_conflicting_documents_are_separate_causes_and_flagged(corpus: list[CorpusEntry]) -> None:
    payload = mock_input(FailureCategory.UNIT_TEST)
    stub = StubKnowledgeRetriever(
        [
            e
            for e in corpus
            if e.metadata.doc_id in {"KB-UT-001", "KB-UT-005"}
            and (e.metadata.section or "").startswith("Causes")
        ]
    )
    first = make_agent(stub).run(wrap(payload))
    assert first.payload is not None
    causes = {
        i.doc_id: i
        for i in first.payload.items
        if i.section and i.section.startswith("Causes") and i.stated_cause
    }
    assert {"KB-UT-001", "KB-UT-005"} <= set(causes)
    draft = KnowledgeDraft(
        cause_groups=[
            DraftCauseGroup(
                cause=causes[d].stated_cause or "", evidence_ids=[causes[d].evidence_id]
            )
            for d in ("KB-UT-001", "KB-UT-005")
        ]
    )
    out = make_agent(StubKnowledgeRetriever(stub.corpus), FakeLLMClient(response=draft)).run(
        wrap(payload)
    )
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert len(out.payload.cause_groups) == 2
    (conflict,) = out.payload.conflicts
    assert set(conflict.group_ids) == {g.group_id for g in out.payload.cause_groups}
    conflict_findings = [
        x for x in out.payload.findings if x.finding_id.startswith("knowledge.conflict")
    ]
    assert len(conflict_findings) == 1
    # Both documents stay in the output: nothing is resolved.
    assert {"KB-UT-001", "KB-UT-005"} <= {i.doc_id for i in out.payload.items}


def test_an_empty_result_says_nothing_was_found(corpus: list[CorpusEntry]) -> None:
    out = make_agent(StubKnowledgeRetriever(corpus, tau_rel=0.999)).run(
        wrap(mock_input(FailureCategory.DOCKER_BUILD))
    )
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert out.payload.items == ()
    assert out.payload.findings[0].citations == ()
    assert set(out.payload.retrieval_status) == {RetrievalStatus.NO_RELEVANT_RESULTS}


def test_low_confidence_keeps_the_items_and_warns(corpus: list[CorpusEntry]) -> None:
    out = make_agent(StubKnowledgeRetriever(corpus, tau_conf=0.999)).run(
        wrap(mock_input(FailureCategory.CONFIG_ENV))
    )
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert out.payload.items
    assert set(out.payload.retrieval_status) == {RetrievalStatus.LOW_CONFIDENCE}
    assert any("Low retrieval confidence" in n for n in out.limitations)


def test_a_retriever_error_gives_a_typed_failure(corpus: list[CorpusEntry]) -> None:
    error = ErrorInfo(
        code="index.corrupted",
        message="index unreadable",
        component="knowledge_rag",
        retryable=False,
    )
    out = make_agent(StubKnowledgeRetriever(corpus, error=error)).run(
        wrap(mock_input(FailureCategory.MISSING_DEPENDENCY))
    )
    assert out.status is AgentStatus.FAILED
    assert out.error == error
