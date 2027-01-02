"""Regression: Fix Recommendation IDs are unique across the jobs of one run.

Before the fix both jobs of a run produced ``fix.1``, so one run-level ``ValidationSummary`` failed
with "a claim has more than one validation entry". The approved rule is ``fix.<job_id>.<n>``.
``alt.<n>`` groups are not validated claims and stay per job.
"""

from __future__ import annotations

from buildsage.agents.fix_recommendation.guard import fix_id
from buildsage.contracts.agents import (
    AgentOutput,
    FixRecommendationInput,
    FixRecommendationOutput,
)
from buildsage.contracts.enums import CitationRole, EpistemicStatus, ValidationOutcome
from buildsage.contracts.findings import FixRecommendation
from buildsage.contracts.report import ValidationEntry, ValidationSummary
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_llm import FakeLLMClient
from buildsage.contracts.testing.stub_retrievers import StubKnowledgeRetriever
from tests.agents.fix_recommendation.conftest import (
    draft_with,
    make_agent,
    rec,
    scenario_input,
    wrap,
)
from tests.agents.knowledge_retrieval.conftest import wrap as knowledge_wrap
from tests.agents.knowledge_retrieval.test_agent import CORPUS
from tests.agents.knowledge_retrieval.test_agent import agent as knowledge_agent
from tests.agents.knowledge_retrieval.test_run_unique_ids import payload_for as knowledge_payload

JOBS = (2002, 2003)
S = CitationRole.SUPPORTS
LOG = f.log_evidence_item().evidence_id


def for_job(payload: FixRecommendationInput, job_id: int) -> FixRecommendationInput:
    """The same input, for another job of the run (validated again)."""
    data = payload.model_dump(mode="json")
    data["classification"]["job_id"] = job_id
    return FixRecommendationInput.model_validate(data)


def run(job_id: int, payload: FixRecommendationInput | None = None) -> FixRecommendationOutput:
    """Backed, unverified, backed: the guard numbers them 1, 2, 3 in draft order."""
    draft = draft_with(rec("A", cites=((LOG, S),)), rec("B", cites=()), rec("C", cites=((LOG, S),)))
    base = payload if payload is not None else f.make_fix_recommendation_input()
    out: AgentOutput[FixRecommendationOutput] = make_agent(FakeLLMClient(response=draft)).run(
        wrap(for_job(base, job_id))
    )
    assert out.payload is not None, out.error
    return out.payload


def every(output: FixRecommendationOutput) -> tuple[FixRecommendation, ...]:
    return (*output.evidence_backed, *output.unverified)


def entry(claim_id: str, kind: str, status: EpistemicStatus) -> ValidationEntry:
    return ValidationEntry(
        claim_id=claim_id,
        claim_kind=kind,
        outcome=ValidationOutcome.ACCEPTED,
        reason="regression test",
        original_status=status,
        final_status=status,
    )


def test_fix_ids_carry_the_job_and_keep_their_numbering() -> None:
    for job in JOBS:
        out = run(job)
        assert [r.recommendation_id for r in out.evidence_backed] == [
            f"fix.{job}.1",
            f"fix.{job}.3",
        ]
        assert [r.recommendation_id for r in out.unverified] == [f"fix.{job}.2"]
    assert fix_id(2002, 7) == "fix.2002.7"


def test_fix_ids_do_not_collide_across_jobs_and_are_deterministic() -> None:
    first, second = ({r.recommendation_id for r in every(run(job))} for job in JOBS)
    assert first
    assert second
    assert not first & second
    assert run(2002) == run(2002)


def test_citations_stay_inside_each_jobs_evidence_view() -> None:
    for job in JOBS:
        payload = for_job(f.make_fix_recommendation_input(), job)
        view = {e.evidence_id for e in payload.evidence_view}
        for recommendation in every(run(job)):
            assert {c.evidence_id for c in recommendation.citations} <= view


def test_alternatives_refer_to_the_job_scoped_ids() -> None:
    payload = scenario_input("conflicting-knowledge")
    assert payload.knowledge_output is not None
    first, second = payload.knowledge_output.items
    draft = draft_with(
        rec("Initialize in setup", cites=((first.evidence_id, S),)),
        rec("Add a null check", cites=((second.evidence_id, S),)),
    )
    for job in JOBS:
        out = make_agent(FakeLLMClient(response=draft)).run(wrap(for_job(payload, job)))
        assert out.payload is not None
        (group,) = out.payload.alternatives
        assert group.group_id == "alt.1"
        assert group.recommendation_ids == (f"fix.{job}.1", f"fix.{job}.2")


def test_one_validation_summary_holds_both_agents_claims_for_two_jobs() -> None:
    """The failure this change fixes: combined multi-job claims must not duplicate an ID."""
    entries: list[ValidationEntry] = []
    for job in JOBS:
        entries += [
            entry(r.recommendation_id, "fix_recommendation", r.status) for r in every(run(job))
        ]
        knowledge = knowledge_agent(StubKnowledgeRetriever(CORPUS)).run(
            knowledge_wrap(knowledge_payload(job))
        )
        assert knowledge.payload is not None
        entries += [entry(x.finding_id, "finding", x.status) for x in knowledge.payload.findings]
    summary = ValidationSummary.from_entries(tuple(entries))
    assert summary.accepted == len(entries) > 4
