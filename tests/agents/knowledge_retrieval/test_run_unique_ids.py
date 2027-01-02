"""Regression: Knowledge Retrieval finding IDs are unique across the jobs of one run.

Before the fix every job produced ``knowledge.doc.1``, ``knowledge.none_found`` and so on, so one
run-level ``ValidationSummary`` over two jobs failed with "a claim has more than one validation
entry". The approved rule puts the job ID into every per-job counter and fixed name.
"""

from __future__ import annotations

import re

import pytest

from buildsage.contracts.agents import (
    AgentOutput,
    KnowledgeRetrievalInput,
    KnowledgeRetrievalOutput,
)
from buildsage.contracts.enums import ClassificationOutcome, ValidationOutcome
from buildsage.contracts.evidence import EvidenceItem
from buildsage.contracts.findings import InvestigationFinding
from buildsage.contracts.pipeline import FailureClassification, LogFacts
from buildsage.contracts.report import ValidationEntry, ValidationSummary
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_llm import FakeLLMClient
from buildsage.contracts.testing.stub_retrievers import StubKnowledgeRetriever
from tests.agents.knowledge_retrieval.conftest import classified, wrap
from tests.agents.knowledge_retrieval.test_agent import CORPUS, agent, first_pass, grouping_draft
from tests.agents.knowledge_retrieval.test_agent import payload as base_payload

JOBS = (2002, 2003)
NUMBERED = re.compile(r"^knowledge\.(doc|conflict)\.(\d+)\.(\d+)$")


def payload_for(job_id: int, **overrides: object) -> KnowledgeRetrievalInput:
    """The same investigation input, for another job of the run."""
    classification = overrides.pop("classification", classified())
    assert isinstance(classification, FailureClassification)
    return base_payload(
        job=f.make_failed_job(job_id=job_id),
        classification=classification.model_copy(update={"job_id": job_id}),
        **overrides,
    )


def run_full(job_id: int) -> tuple[AgentOutput[KnowledgeRetrievalOutput], tuple[EvidenceItem, ...]]:
    """Documents, cause groups and a conflict: every numbered ID kind."""
    llm = FakeLLMClient(response=grouping_draft(first_pass()))
    return agent(StubKnowledgeRetriever(CORPUS), llm).run_with_evidence(wrap(payload_for(job_id)))


def findings_of(out: AgentOutput[KnowledgeRetrievalOutput]) -> tuple[InvestigationFinding, ...]:
    assert out.payload is not None, out.error
    return out.payload.findings


def accepted(finding: InvestigationFinding) -> ValidationEntry:
    return ValidationEntry(
        claim_id=finding.finding_id,
        claim_kind="finding",
        outcome=ValidationOutcome.ACCEPTED,
        reason="regression test",
        original_status=finding.status,
        final_status=finding.status,
    )


def test_numbered_ids_carry_the_job_and_do_not_collide() -> None:
    by_job = {job: findings_of(run_full(job)[0]) for job in JOBS}
    ids = {job: [x.finding_id for x in found] for job, found in by_job.items()}
    assert not set(ids[2002]) & set(ids[2003])
    kinds = set()
    for job, found in by_job.items():
        for finding in found:
            match = NUMBERED.match(finding.finding_id)
            assert match is not None, finding.finding_id
            kinds.add(match.group(1))
            assert int(match.group(2)) == job == finding.job_id
    assert kinds == {"doc", "conflict"}


def test_numbering_is_unchanged_apart_from_the_job() -> None:
    first, second = ([x.finding_id for x in findings_of(run_full(job)[0])] for job in JOBS)
    assert [i.replace(".2002.", ".2003.") for i in first] == second
    docs = [i for i in first if i.startswith("knowledge.doc.")]
    assert docs == [f"knowledge.doc.2002.{n}" for n in range(1, len(docs) + 1)]
    conflicts = [i for i in first if i.startswith("knowledge.conflict.")]
    assert conflicts == ["knowledge.conflict.2002.1"]


def test_ids_are_deterministic() -> None:
    once, twice = run_full(2002)[0], run_full(2002)[0]
    assert once.payload == twice.payload


def test_citations_still_resolve_to_the_returned_evidence() -> None:
    for job in JOBS:
        out, evidence = run_full(job)
        known = {e.evidence_id for e in evidence}
        for finding in findings_of(out):
            assert finding.citations, finding.finding_id
            assert {c.evidence_id for c in finding.citations} <= known


@pytest.mark.parametrize(
    ("kind", "overrides", "retriever"),
    [
        (
            "not_searched",
            {
                "classification": f.make_failure_classification(
                    outcome=ClassificationOutcome.UNSUPPORTED, category=None
                )
            },
            StubKnowledgeRetriever(CORPUS),
        ),
        (
            "no_query",
            {"log_facts": LogFacts(), "log_findings_summary": ()},
            StubKnowledgeRetriever(CORPUS),
        ),
        ("none_found", {}, StubKnowledgeRetriever(CORPUS, tau_rel=0.999)),
    ],
)
def test_fixed_name_ids_carry_the_job(
    kind: str, overrides: dict[str, object], retriever: StubKnowledgeRetriever
) -> None:
    found = {
        job: findings_of(agent(retriever).run(wrap(payload_for(job, **dict(overrides)))))
        for job in JOBS
    }
    for job, (finding,) in found.items():
        assert finding.finding_id == f"knowledge.{kind}.{job}"
        assert finding.job_id == job
        assert finding.citations == ()


def test_a_run_level_validation_summary_accepts_two_jobs() -> None:
    claims = [x for job in JOBS for x in findings_of(run_full(job)[0])]
    empty = StubKnowledgeRetriever(CORPUS, tau_rel=0.999)
    claims += [x for job in JOBS for x in findings_of(agent(empty).run(wrap(payload_for(job))))]
    summary = ValidationSummary.from_entries(tuple(accepted(x) for x in claims))
    assert summary.accepted == len(claims)
