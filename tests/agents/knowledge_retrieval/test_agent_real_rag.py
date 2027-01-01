"""Task 16.4: the Knowledge Retrieval Agent with the real Knowledge RAG (integration point I-1).

The real ``KnowledgeRetriever`` over the real knowledge base, ingested into a temporary store. The
default run uses ``FakeEmbedder`` (offline, CI). The ``eval`` run uses the real model and needs it
cached locally (``HF_HUB_OFFLINE=1``).

For every relevant 11.4 query, the agent gets the query text as the log message and the query's
category as the classification, and must return the expected documents. ``KNOWN_MISSES`` lists the
documents that the retriever itself does not rank in the top results for a query (the same misses
appear in the Phase 2 retrieval evaluation). The agent must not lose anything else.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from buildsage.agents.knowledge_retrieval.agent import KnowledgeRetrievalAgent
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import KnowledgeRetrievalInput
from buildsage.contracts.enums import AgentStatus, FailureCategory
from buildsage.contracts.pipeline import LogFacts
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.contracts.testing.fake_llm import FakeLLMClient
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.ingest import ingest_directory
from buildsage.knowledge_rag.retriever import KnowledgeRetriever
from tests.agents.knowledge_retrieval.conftest import KNOWLEDGE_BASE, ROOT

QUERIES = ROOT / "datasets" / "dev_b" / "retrieval" / "queries.jsonl"
KNOWN_MISSES: dict[str, frozenset[str]] = {
    "ut-03": frozenset({"INC-2025-011"}),
    "sig-01": frozenset({"KB-UT-003"}),
}


def relevant_queries() -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in QUERIES.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [q for q in rows if q["kind"] == "relevant" and q["category"]]


def agent_input(query: dict[str, Any]) -> KnowledgeRetrievalInput:
    return KnowledgeRetrievalInput(
        job=f.make_failed_job(),
        classification=f.make_failure_classification(category=FailureCategory(query["category"])),
        log_facts=LogFacts(message=query["text"][:4000]),
    )


def build_agent(tmp: Path, embedder: Embedder) -> tuple[KnowledgeRetrievalAgent, KnowledgeIndex]:
    config = KnowledgeRagConfig()
    index = KnowledgeIndex(tmp / "store", config)
    report = ingest_directory(KNOWLEDGE_BASE, index, embedder, config)
    assert report.index_chunk_count > 0
    agent = KnowledgeRetrievalAgent(
        KnowledgeRetriever(index, embedder), FakeLLMClient(), PromptFramer(max_prompt_tokens=8000)
    )
    return agent, index


@pytest.fixture(scope="module")
def fake_agent(tmp_path_factory: pytest.TempPathFactory) -> Iterator[KnowledgeRetrievalAgent]:
    agent, index = build_agent(tmp_path_factory.mktemp("kra-real"), FakeEmbedder(dimension=64))
    yield agent
    index.close()


def check(agent: KnowledgeRetrievalAgent, query: dict[str, Any]) -> None:
    out, evidence = agent.run_with_evidence(f.wrap_agent_input(agent_input(query)))
    assert out.status is AgentStatus.OK, out.error
    assert out.payload is not None
    found = {i.doc_id for i in out.payload.items}
    expected = set(query["expected_relevant"])
    missing = expected - found
    assert missing <= KNOWN_MISSES.get(query["query_id"], frozenset()), (query["query_id"], missing)
    assert expected & found, query["query_id"]
    assert {e.evidence_id for e in evidence} == {i.evidence_id for i in out.payload.items}


@pytest.mark.parametrize("query", relevant_queries(), ids=lambda q: q["query_id"])
def test_expected_documents_are_found_through_the_agent(
    fake_agent: KnowledgeRetrievalAgent, query: dict[str, Any]
) -> None:
    check(fake_agent, query)


def test_every_category_is_covered_by_the_queries() -> None:
    assert {q["category"] for q in relevant_queries()} == {c.value for c in FailureCategory}


@pytest.mark.eval
@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="needs the knowledge-embeddings extra and a cached model",
)
def test_expected_documents_are_found_with_the_real_model(tmp_path: Path) -> None:
    from buildsage.knowledge_rag.embedding import SentenceTransformerEmbedder

    agent, index = build_agent(tmp_path, SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5"))
    try:
        for query in relevant_queries():
            check(agent, query)
    finally:
        index.close()
