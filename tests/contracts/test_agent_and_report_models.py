"""Unit tests for agent, synthesis, report and state contracts (tasks 2.6, 2.7)."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from pydantic import ValidationError

from buildsage.contracts.agents import (
    FIX_INPUT_NAMES,
    AgentInput,
    AgentOutput,
    CodeInvestigationOutput,
    FixRecommendationInput,
    FixRecommendationOutput,
    KnowledgeRetrievalOutput,
    LogAnalysisInput,
    LogAnalysisOutput,
)
from buildsage.contracts.enums import (
    AgentStatus,
    CitationRole,
    EpistemicStatus,
    InvestigationStatus,
    RetrievalStatus,
    SectionAvailability,
    SourceType,
    SupportLevel,
    ValidationOutcome,
)
from buildsage.contracts.evidence import Citation
from buildsage.contracts.findings import (
    AlternativeGroup,
    CauseGroup,
    FixRecommendation,
    InsufficientEvidence,
    InvestigationFinding,
    JobSynthesis,
    KnowledgeConflict,
    RootCause,
    SynthesisOutput,
)
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.report import (
    SECTION_ORDER,
    SECTION_QUESTIONS,
    InvestigationReport,
    InvestigationRequest,
    InvestigationState,
    JobReport,
    ReportSection,
    ReportSectionKey,
    RunSummary,
    ValidationEntry,
    ValidationSummary,
)
from buildsage.contracts.testing import factories as f

ERROR = ErrorInfo(code="llm.timeout", message="timed out", component="llm", retryable=True)


# --------------------------------------------------------------------------- independence
def test_developer_b_can_build_a_complete_fix_input_from_the_schemas_alone() -> None:
    """The factory imports only ``buildsage.contracts``. No Developer A package is involved."""
    full = f.make_fix_recommendation_input()
    assert full.absent_inputs() == ()
    assert full.log_output is not None
    assert full.code_output is not None
    assert full.knowledge_output is not None
    assert full.root_causes is not None
    assert {e.evidence_id for e in full.evidence_view} >= {
        c.evidence_id for fnd in full.log_output.findings for c in fnd.citations
    }


@pytest.mark.parametrize(
    "absent",
    [
        subset
        for r in range(len(FIX_INPUT_NAMES) + 1)
        for subset in itertools.combinations(FIX_INPUT_NAMES, r)
    ],
)
def test_every_optional_fix_input_may_be_absent(absent: tuple[str, ...]) -> None:
    value = f.make_fix_recommendation_input(absent=absent)  # type: ignore[arg-type]
    assert set(value.absent_inputs()) == set(absent)
    restored = FixRecommendationInput.model_validate_json(value.model_dump_json())
    assert restored == value


def test_fix_input_needs_only_a_classification() -> None:
    value = FixRecommendationInput(classification=f.make_failure_classification())
    assert value.absent_inputs() == FIX_INPUT_NAMES
    with pytest.raises(ValidationError, match="classification"):
        FixRecommendationInput()  # type: ignore[call-arg]


def test_root_causes_in_fix_input_is_optional_q3() -> None:
    assert FixRecommendationInput.model_fields["root_causes"].is_required() is False


def test_fix_input_rejects_duplicate_evidence() -> None:
    item = f.log_evidence_item()
    with pytest.raises(ValidationError, match="duplicate"):
        FixRecommendationInput(
            classification=f.make_failure_classification(), evidence_view=(item, item)
        )


# --------------------------------------------------------------------------- envelopes
def test_envelope_round_trip_keeps_the_concrete_payload_type() -> None:
    env = f.wrap_agent_input(f.make_log_analysis_input())
    cls = type(env)
    restored = cls.model_validate_json(env.model_dump_json())
    assert restored == env
    assert isinstance(restored.payload, LogAnalysisInput)
    assert AgentInput[LogAnalysisInput] is cls


def test_envelope_rejects_the_wrong_payload_type() -> None:
    with pytest.raises(ValidationError):
        AgentInput[LogAnalysisInput](
            investigation_id="i",
            job_id=1,
            payload=f.make_failure_classification(),
            context_budget=10,
        )
    with pytest.raises(ValidationError):
        f.wrap_agent_input(f.make_log_analysis_input(), context_budget=0)


def test_agent_output_status_rules() -> None:
    payload = f.make_log_analysis_output()
    ok = AgentOutput[LogAnalysisOutput](
        agent="log_analysis", status=AgentStatus.OK, payload=payload
    )
    assert ok.error is None
    AgentOutput[LogAnalysisOutput](
        agent="log_analysis", status=AgentStatus.DEGRADED, payload=payload, error=ERROR
    )
    failed = AgentOutput[LogAnalysisOutput](
        agent="log_analysis", status=AgentStatus.FAILED, error=ERROR
    )
    assert failed.payload is None
    bad: list[dict[str, Any]] = [
        {"status": AgentStatus.FAILED},  # failed without error
        {"status": AgentStatus.FAILED, "error": ERROR, "payload": payload},
        {"status": AgentStatus.OK},  # ok without payload
        {"status": AgentStatus.OK, "payload": payload, "error": ERROR},
        {"status": AgentStatus.DEGRADED},
    ]
    for extra in bad:
        with pytest.raises(ValidationError):
            AgentOutput[LogAnalysisOutput](agent="log_analysis", **extra)


# --------------------------------------------------------------------------- agent outputs
def test_agent_outputs_only_carry_findings_of_their_own_source() -> None:
    log_finding = f.make_log_finding()
    with pytest.raises(ValidationError, match="source"):
        CodeInvestigationOutput(findings=(log_finding,), retrieval_status=RetrievalStatus.SUCCESS)
    with pytest.raises(ValidationError, match="source"):
        KnowledgeRetrievalOutput(findings=(log_finding,))
    with pytest.raises(ValidationError, match="duplicate"):
        LogAnalysisOutput(findings=(log_finding, log_finding))


def test_log_analysis_input_must_be_consistent() -> None:
    with pytest.raises(ValidationError, match="different job"):
        LogAnalysisInput(
            job=f.make_failed_job(),
            classification=f.make_failure_classification(job_id=999),
            run=f.make_workflow_run(),
        )
    with pytest.raises(ValidationError, match="different run"):
        LogAnalysisInput(
            job=f.make_failed_job(run_id=5),
            classification=f.make_failure_classification(),
            run=f.make_workflow_run(),
        )


def test_knowledge_output_references_must_exist() -> None:
    item = f.make_knowledge_item()
    group = CauseGroup(group_id="g1", cause="c", item_evidence_ids=(item.evidence_id,))
    other = CauseGroup(group_id="g2", cause="d", item_evidence_ids=(item.evidence_id,))
    ok = KnowledgeRetrievalOutput(
        items=(item,),
        cause_groups=(group, other),
        conflicts=(KnowledgeConflict(group_ids=("g1", "g2"), reason="different causes"),),
    )
    assert len(ok.conflicts) == 1  # conflicts are kept, never resolved
    with pytest.raises(ValidationError, match="unknown item"):
        KnowledgeRetrievalOutput(cause_groups=(group,))
    with pytest.raises(ValidationError, match="unknown group"):
        KnowledgeRetrievalOutput(
            items=(item,),
            cause_groups=(group,),
            conflicts=(KnowledgeConflict(group_ids=("g1", "zzz"), reason="r"),),
        )
    with pytest.raises(ValidationError, match="two different"):
        KnowledgeConflict(group_ids=("g1", "g1"), reason="r")


# --------------------------------------------------------------------------- fix recommendations
def test_recommendation_is_never_a_confirmed_observation() -> None:
    with pytest.raises(ValidationError, match="confirmed_observation"):
        f.make_fix_recommendation(status=EpistemicStatus.CONFIRMED_OBSERVATION)


def test_recommendation_needs_a_verification_step() -> None:
    with pytest.raises(ValidationError, match="verification_steps"):
        f.make_fix_recommendation(verification_steps=())


def test_fix_output_groups() -> None:
    backed = f.make_fix_recommendation()
    unverified = f.make_fix_recommendation(
        recommendation_id="fix-2",
        status=EpistemicStatus.UNVERIFIED_POSSIBILITY,
        citations=(),
        no_direct_evidence=True,
    )
    out = FixRecommendationOutput(
        evidence_backed=(backed,),
        unverified=(unverified,),
        alternatives=(
            AlternativeGroup(group_id="alt", recommendation_ids=("fix-1", "fix-2"), reason="r"),
        ),
        missing_inputs=("code_output",),
    )
    assert out.evidence_backed[0].status is EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
    with pytest.raises(ValidationError, match="supports"):
        FixRecommendationOutput(evidence_backed=(f.make_fix_recommendation(citations=()),))
    with pytest.raises(ValidationError, match="evidence_supported_hypothesis"):
        FixRecommendationOutput(evidence_backed=(unverified,))
    with pytest.raises(ValidationError, match="unverified_possibility"):
        FixRecommendationOutput(unverified=(backed,))
    with pytest.raises(ValidationError, match="no_direct_evidence"):
        FixRecommendationOutput(
            unverified=(
                f.make_fix_recommendation(
                    status=EpistemicStatus.UNVERIFIED_POSSIBILITY, citations=()
                ),
            )
        )
    with pytest.raises(ValidationError, match="duplicate"):
        FixRecommendationOutput(evidence_backed=(backed, backed))
    with pytest.raises(ValidationError, match="unknown recommendation"):
        FixRecommendationOutput(
            alternatives=(
                AlternativeGroup(group_id="a", recommendation_ids=("x", "y"), reason="r"),
            )
        )
    with pytest.raises(ValidationError, match="evidence_needed"):
        FixRecommendationOutput(insufficient_evidence=True)


# --------------------------------------------------------------------------- synthesis
def test_root_cause_and_insufficient_evidence_rules() -> None:
    cause = f.make_root_cause()
    assert JobSynthesis(job_id=1, root_causes=(cause,)).root_causes == (cause,)
    possibility = f.make_root_cause(
        root_cause_id="rc-2",
        status=EpistemicStatus.UNVERIFIED_POSSIBILITY,
        support_level=SupportLevel.NONE,
    )
    ok = JobSynthesis(
        job_id=1,
        root_causes=(possibility,),
        insufficient_evidence=InsufficientEvidence(missing=("no code evidence",)),
    )
    assert ok.insufficient_evidence is not None
    with pytest.raises(ValidationError, match="insufficient"):
        JobSynthesis(
            job_id=1,
            root_causes=(cause,),
            insufficient_evidence=InsufficientEvidence(missing=("x",)),
        )
    with pytest.raises(ValidationError):
        InsufficientEvidence(missing=())
    assert cause.contradicting_ids == ()
    contradicted = f.make_root_cause(
        citations=(Citation(evidence_id="ev_" + "b" * 24, role=CitationRole.CONTRADICTS),)
    )
    assert contradicted.contradicting_ids == ("ev_" + "b" * 24,)


def test_support_level_is_ordinal_never_numeric() -> None:
    with pytest.raises(ValidationError):
        f.make_root_cause(support_level=0.9)
    with pytest.raises(ValidationError):
        f.make_root_cause(support_level="90%")


def test_synthesis_output_checks() -> None:
    out = f.make_synthesis_output()
    assert out.per_job[0].root_causes
    assert f.make_synthesis_output(insufficient=True).per_job[0].insufficient_evidence is not None
    job = JobSynthesis(job_id=1)
    with pytest.raises(ValidationError, match="duplicate"):
        SynthesisOutput(per_job=(job, job))
    from buildsage.contracts.findings import RootCauseConflict

    with pytest.raises(ValidationError, match="unknown root cause"):
        SynthesisOutput(
            per_job=(job,),
            conflicts=(RootCauseConflict(conflict_group="g", root_cause_ids=("a", "b")),),
        )


def test_synthesis_input_is_consistent() -> None:
    assert f.make_synthesis_input().job_id == f.JOB_ID
    with pytest.raises(ValidationError, match="different job"):
        f.make_synthesis_input(job_id=1)
    # Log output may be absent when the job has no log.
    assert f.make_synthesis_input(log_output=None).log_output is None


# --------------------------------------------------------------------------- validation summary
def _entry(**kw: Any) -> ValidationEntry:
    values: dict[str, Any] = {
        "claim_id": "c1",
        "claim_kind": "finding",
        "outcome": ValidationOutcome.ACCEPTED,
        "reason": "ok",
        "original_status": EpistemicStatus.CONFIRMED_OBSERVATION,
        "final_status": EpistemicStatus.CONFIRMED_OBSERVATION,
    }
    return ValidationEntry(**{**values, **kw})


def test_validation_entry_rules() -> None:
    assert _entry()
    assert _entry(
        outcome=ValidationOutcome.DOWNGRADED,
        final_status=EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
    )
    assert _entry(outcome=ValidationOutcome.UNSUPPORTED_CONCLUSION, final_status=None)
    assert _entry(
        outcome=ValidationOutcome.KEPT_UNVERIFIED,
        original_status=EpistemicStatus.UNVERIFIED_POSSIBILITY,
        final_status=EpistemicStatus.UNVERIFIED_POSSIBILITY,
    )
    with pytest.raises(ValidationError, match="never raises"):
        _entry(
            original_status=EpistemicStatus.UNVERIFIED_POSSIBILITY,
            final_status=EpistemicStatus.CONFIRMED_OBSERVATION,
        )
    with pytest.raises(ValidationError, match="excluded"):
        _entry(outcome=ValidationOutcome.UNSUPPORTED_CONCLUSION)
    with pytest.raises(ValidationError, match="excluded"):
        _entry(final_status=None)
    with pytest.raises(ValidationError, match="lower"):
        _entry(outcome=ValidationOutcome.DOWNGRADED)
    with pytest.raises(ValidationError, match="keeps its status"):
        _entry(
            final_status=EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
        )


def test_validation_summary_counts_must_match_entries() -> None:
    entries = (
        _entry(claim_id="a"),
        _entry(claim_id="b", outcome=ValidationOutcome.UNSUPPORTED_CONCLUSION, final_status=None),
    )
    summary = ValidationSummary.from_entries(entries)
    assert (summary.accepted, summary.unsupported_conclusion) == (1, 1)
    with pytest.raises(ValidationError, match="counts"):
        ValidationSummary(entries=entries, accepted=2)
    with pytest.raises(ValidationError, match="more than one"):
        ValidationSummary.from_entries((_entry(), _entry()))


# --------------------------------------------------------------------------- report
def _sections(**override: Any) -> tuple[ReportSection, ...]:
    out = []
    for key in SECTION_ORDER:
        values: dict[str, Any] = {
            "key": key,
            "question": SECTION_QUESTIONS[key],
            "availability": SectionAvailability.ANSWERED,
            "content": "text",
        }
        values.update(override.get(key.value, {}))
        out.append(ReportSection(**values))
    return tuple(out)


def _job_report(**kw: Any) -> JobReport:
    values: dict[str, Any] = {
        "job": f.make_failed_job(),
        "classification": f.make_failure_classification(),
        "sections": _sections(),
    }
    return JobReport(**{**values, **kw})


def _report(**kw: Any) -> InvestigationReport:
    values: dict[str, Any] = {
        "investigation_id": f.INVESTIGATION_ID,
        "generated_at": f.NOW,
        "run": f.make_workflow_run(),
        "run_summary": RunSummary(summary="s", failed_job_count=1, investigated_job_count=1),
        "sections": _sections(),
    }
    return InvestigationReport(**{**values, **kw})


def test_the_eight_questions_are_fixed_section_keys() -> None:
    assert [k.value for k in SECTION_ORDER] == [
        "what_failed",
        "where_failed",
        "error_detected",
        "relevant_code",
        "underlying_cause",
        "supporting_evidence",
        "fix",
        "verification",
    ]
    assert list(SECTION_QUESTIONS.values()) == [
        "What failed?",
        "Where did it fail?",
        "What error or failure pattern was detected?",
        "Which source files or tests are relevant?",
        "What could be the underlying cause?",
        "What evidence supports that explanation?",
        "What can be done to fix it?",
        "How can the fix be verified?",
    ]
    assert len(_report().sections) == 8


def test_report_needs_all_eight_sections_in_order() -> None:
    sections = _sections()
    with pytest.raises(ValidationError, match="eight"):
        _report(sections=sections[:7])
    with pytest.raises(ValidationError, match="eight"):
        _report(sections=tuple(reversed(sections)))
    with pytest.raises(ValidationError, match="eight"):
        _job_report(sections=sections[:3])


def test_a_section_that_is_not_answered_must_say_what_is_missing() -> None:
    key = ReportSectionKey.UNDERLYING_CAUSE
    ReportSection(
        key=key,
        question=SECTION_QUESTIONS[key],
        availability=SectionAvailability.INSUFFICIENT_EVIDENCE,
        missing=("no code evidence",),
    )
    for availability in (
        SectionAvailability.INSUFFICIENT_EVIDENCE,
        SectionAvailability.UNAVAILABLE_DUE_TO_FAILURE,
    ):
        with pytest.raises(ValidationError, match="missing"):
            ReportSection(key=key, question=SECTION_QUESTIONS[key], availability=availability)
    with pytest.raises(ValidationError, match="content"):
        ReportSection(
            key=key, question=SECTION_QUESTIONS[key], availability=SectionAvailability.ANSWERED
        )
    with pytest.raises(ValidationError, match="question"):
        ReportSection(
            key=key, question="wrong?", availability=SectionAvailability.ANSWERED, content="x"
        )


def test_partial_status_and_failed_components() -> None:
    assert _report().partial is False
    partial = _report(partial=True, failed_components=("investigate_code",))
    assert partial.failed_components == ("investigate_code",)
    with pytest.raises(ValidationError, match="partial"):
        _report(failed_components=("investigate_code",))


def test_every_citation_must_resolve_to_report_evidence() -> None:
    item = f.log_evidence_item()
    cited = _sections(
        what_failed={
            "citations": (Citation(evidence_id=item.evidence_id, role=CitationRole.SUPPORTS),)
        }
    )
    with pytest.raises(ValidationError, match="resolve"):
        _report(sections=cited)
    assert _report(sections=cited, evidence=(item,))
    job = _job_report(confirmed_observations=(f.make_log_finding(),))
    with pytest.raises(ValidationError, match="resolve"):
        _report(jobs=(job,))
    assert _report(jobs=(job,), evidence=(item,))


def test_job_report_groups_findings_by_status_and_excludes_unverified_root_causes() -> None:
    finding = f.make_log_finding()
    with pytest.raises(ValidationError, match="wrong status group"):
        _job_report(hypotheses=(finding,))
    with pytest.raises(ValidationError, match="different job"):
        _job_report(confirmed_observations=(f.make_log_finding(job_id=1),))
    unverified = f.make_root_cause(
        status=EpistemicStatus.UNVERIFIED_POSSIBILITY, support_level=SupportLevel.NONE
    )
    with pytest.raises(ValidationError, match="unverified possibility"):
        _job_report(root_causes=(unverified,))
    assert _job_report(possibilities_to_investigate=(unverified,))
    with pytest.raises(ValidationError, match="only unverified"):
        _job_report(possibilities_to_investigate=(f.make_root_cause(),))
    unverified_fix = f.make_fix_recommendation(
        status=EpistemicStatus.UNVERIFIED_POSSIBILITY, citations=(), no_direct_evidence=True
    )
    with pytest.raises(ValidationError, match="evidence-backed fixes"):
        _job_report(fixes_evidence_backed=(unverified_fix,))
    with pytest.raises(ValidationError, match="unverified fixes"):
        _job_report(fixes_unverified=(f.make_fix_recommendation(),))


def test_report_supports_multiple_jobs_and_a_run_summary() -> None:
    jobs = (
        _job_report(),
        _job_report(
            job=f.make_failed_job(job_id=3003),
            classification=f.make_failure_classification(job_id=3003),
        ),
    )
    report = _report(
        jobs=jobs,
        run_summary=RunSummary(summary="two jobs", failed_job_count=2, investigated_job_count=2),
    )
    assert len(report.jobs) == 2
    with pytest.raises(ValidationError, match="duplicate job"):
        _report(jobs=(jobs[0], jobs[0]))
    with pytest.raises(ValidationError, match="investigated"):
        RunSummary(summary="s", failed_job_count=1, investigated_job_count=2)


def test_report_schema_version_major_must_match() -> None:
    assert _report().schema_version == "1.1"
    assert _report(schema_version="1.7")
    with pytest.raises(ValidationError, match="major"):
        _report(schema_version="2.0")


# --------------------------------------------------------------------------- state and request
def test_draft_state_defaults_and_evidence_keys() -> None:
    request = InvestigationRequest(repository=f.REPOSITORY, run_id=f.RUN_ID)
    state = InvestigationState(investigation_id="i1", request=request)
    assert state.status is InvestigationStatus.QUEUED
    assert state.step_count == 0
    item = f.log_evidence_item()
    assert InvestigationState(
        investigation_id="i1", request=request, evidence={item.evidence_id: item}
    )
    with pytest.raises(ValidationError, match="keys"):
        InvestigationState(
            investigation_id="i1", request=request, evidence={"ev_" + "0" * 24: item}
        )


def test_investigation_request_validates_the_repository() -> None:
    with pytest.raises(ValidationError):
        InvestigationRequest(repository={"owner": "a", "name": "b", "full_name": "x/y"}, run_id=1)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        InvestigationRequest(repository=f.REPOSITORY, run_id=0)


def test_findings_may_arrive_unvalidated() -> None:
    """The validator, not the model, excludes a confirmed claim without support."""
    finding = InvestigationFinding(
        finding_id="f1",
        job_id=1,
        source=SourceType.LOG,
        statement="s",
        status=EpistemicStatus.CONFIRMED_OBSERVATION,
        produced_by="log_analysis",
    )
    assert finding.citations == ()
    assert RootCause  # imported for the contract surface
    assert FixRecommendation
