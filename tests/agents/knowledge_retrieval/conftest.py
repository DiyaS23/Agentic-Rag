"""Fixtures of the Knowledge Retrieval Agent tests (Developer B). No Developer A code is used."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import AgentInput, KnowledgeRetrievalInput
from buildsage.contracts.enums import ClassificationOutcome, FailureCategory
from buildsage.contracts.evidence import KnowledgeRef
from buildsage.contracts.pipeline import (
    CategoryCandidate,
    FailureClassification,
    LogFacts,
)
from buildsage.contracts.retrieval import KnowledgeResultMetadata
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.stub_retrievers import CorpusEntry
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.ingest import build_corpus_records
from buildsage.knowledge_rag.loader import load_corpus
from buildsage.knowledge_rag.validation import validate_documents

ROOT = Path(__file__).resolve().parents[3]
MOCKS = ROOT / "datasets" / "dev_b" / "mocks"
KNOWLEDGE_BASE = ROOT / "knowledge_base"
CATEGORIES = tuple(FailureCategory)


def load_mock(name: str) -> Any:
    return json.loads((MOCKS / f"{name}.json").read_text(encoding="utf-8"))


def mock_input(category: FailureCategory) -> KnowledgeRetrievalInput:
    """The agent input of one category, from the 11.5 mocks."""
    classification = FailureClassification.model_validate(
        load_mock(f"classification_{category.value}")
    )
    facts = LogFacts.model_validate(load_mock(f"log_facts_{category.value}"))
    summary = tuple(
        finding["statement"] for finding in load_mock(f"log_analysis_{category.value}")["findings"]
    )
    return KnowledgeRetrievalInput(
        job=f.make_failed_job(job_id=classification.job_id),
        classification=classification,
        log_facts=facts,
        log_findings_summary=summary,
    )


def wrap(payload: KnowledgeRetrievalInput) -> AgentInput[KnowledgeRetrievalInput]:
    return f.wrap_agent_input(payload, job_id=payload.job.job_id, context_budget=4000)


def classified(category: FailureCategory = FailureCategory.UNIT_TEST) -> FailureClassification:
    return f.make_failure_classification(category=category)


def ambiguous(*categories: FailureCategory) -> FailureClassification:
    return f.make_failure_classification(
        outcome=ClassificationOutcome.AMBIGUOUS,
        category=None,
        candidates=tuple(CategoryCandidate(category=c) for c in categories),
    )


def unsupported() -> FailureClassification:
    return f.make_failure_classification(outcome=ClassificationOutcome.UNSUPPORTED, category=None)


def kb_corpus() -> list[CorpusEntry]:
    """Every chunk of the real knowledge base as a stub corpus entry (B's own data and code)."""
    config = KnowledgeRagConfig()
    documents, _ = validate_documents(load_corpus(KNOWLEDGE_BASE), config)
    records, _ = build_corpus_records(documents, "fake", config)
    entries: list[CorpusEntry] = []
    for doc in documents:
        if doc.status != "active":
            continue
        for record in records[doc.doc_id]:
            section = str(record.metadata["section"])
            entries.append(
                CorpusEntry(
                    entry_id=record.chunk_id,
                    content=record.text,
                    evidence_ref=KnowledgeRef(
                        doc_id=doc.doc_id, section=section, version=str(doc.version)
                    ),
                    metadata=KnowledgeResultMetadata(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        category=doc.categories[0],
                        doc_type=doc.contract_doc_type,  # type: ignore[arg-type]
                        section=section,
                    ),
                )
            )
    return entries


@pytest.fixture(scope="session")
def corpus() -> list[CorpusEntry]:
    return kb_corpus()


@pytest.fixture
def framer() -> PromptFramer:
    return PromptFramer(max_prompt_tokens=6000, token_factory=lambda: "BOUNDARY0123456789")
