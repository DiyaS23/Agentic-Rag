"""Tests for the Phase 1 review corrections (contract decisions 3 to 12)."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from buildsage.common.errors import RateLimitedError
from buildsage.contracts import protocols
from buildsage.contracts.agents import (
    FIX_INPUT_NAMES,
    CodeInvestigationOutput,
    FixRecommendationInput,
    FixRecommendationOutput,
)
from buildsage.contracts.enums import (
    CitationRole,
    EpistemicStatus,
    RetrievalStatus,
    SourceType,
    SupportLevel,
)
from buildsage.contracts.evidence import (
    Citation,
    CodeRef,
    EvidenceItem,
    KnowledgeRef,
    LogRef,
    content_sha256,
    derive_evidence_id,
)
from buildsage.contracts.findings import (
    CodeLocation,
    FixRecommendation,
    InvestigationFinding,
    RootCause,
)
from buildsage.contracts.pipeline import (
    FailedJob,
    JobStep,
    LogSegment,
    ProcessedLog,
    WorkflowJob,
)
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_github import FakeGitHubClient
from tests.contracts import strategies as strat

SHA = "ab" * 32
EPOCH_FIELDS = {"run_id": 1, "job_id": 2, "step_name": "t", "start_line": 3, "end_line": 4}


# --------------------------------------------------------------------------- 3. evidence IDs
def _segment(**kw: Any) -> LogSegment:
    values: dict[str, Any] = {
        "run_id": 1,
        "job_id": 2,
        "start_line": 10,
        "end_line": 12,
        "log_sha256": SHA,
        "text": "identical text",
        "kind": "error",
        "step_name": "build",
    }
    return LogSegment.create(**{**values, **kw})


def test_identical_content_at_different_places_has_different_ids() -> None:
    base = _segment()
    others = [
        _segment(job_id=3),
        _segment(run_id=2),
        _segment(start_line=11),
        _segment(end_line=13),
        _segment(step_name="test"),
        _segment(log_sha256="cd" * 32),
    ]
    ids = {s.segment_id for s in [base, *others]}
    assert len(ids) == 1 + len(others)
    assert all(s.text == base.text for s in others)
    assert len({content_sha256(s.text) for s in [base, *others]}) == 1  # same content hash


def test_the_same_location_always_gives_the_same_id() -> None:
    assert _segment().segment_id == _segment().segment_id
    assert _segment().segment_id == derive_evidence_id(_segment().log_ref)


def test_the_id_does_not_depend_on_the_content_alone_or_at_all() -> None:
    a, b = _segment(text="one"), _segment(text="two")
    assert a.segment_id == b.segment_id  # one location, one ID
    ia, ib = a.to_evidence_item(), b.to_evidence_item()
    assert ia.content_hash != ib.content_hash  # integrity differs, identity does not
    assert ia.evidence_id != ia.content_hash
    assert content_sha256("identical text").removeprefix("ev_") not in derive_evidence_id(
        _segment().log_ref
    )


def test_evidence_items_with_equal_content_but_different_references_stay_distinct() -> None:
    refs = [
        LogRef(**EPOCH_FIELDS, log_sha256=SHA),
        CodeRef(repository="a/b", commit_sha="abcdef1", path="X.java", start_line=1, end_line=2),
        KnowledgeRef(doc_id="d"),
    ]
    items = [EvidenceItem.create(reference=r, content="same", registered_by="t") for r in refs]
    assert len({i.evidence_id for i in items}) == 3
    assert len({i.content_hash for i in items}) == 1


def test_log_evidence_traces_back_to_run_job_and_line_range() -> None:
    seg = _segment()
    ref = seg.log_ref
    assert (ref.run_id, ref.job_id, ref.start_line, ref.end_line, ref.log_sha256) == (
        1,
        2,
        10,
        12,
        SHA,
    )
    item = seg.to_evidence_item()
    assert isinstance(item.reference, LogRef)
    assert item.reference == ref
    with pytest.raises(ValidationError, match="run_id"):
        LogRef(job_id=2, start_line=1, end_line=1, log_sha256=SHA)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="log_sha256"):
        LogRef(run_id=1, job_id=2, start_line=1, end_line=1)  # type: ignore[call-arg]


# --------------------------------------------------------------------------- 4. CodeLocation
def _registry() -> dict[str, EvidenceItem]:
    item = f.code_evidence_item()
    return {item.evidence_id: item}


def test_a_code_location_requires_an_evidence_id() -> None:
    values = f.make_code_location().model_dump()
    values.pop("evidence_id")
    with pytest.raises(ValidationError, match="evidence_id"):
        CodeLocation(**values)
    with pytest.raises(ValidationError):
        f.make_code_location(evidence_id="not-an-evidence-id")


def test_valid_locations_have_no_problems() -> None:
    output = f.make_code_investigation_output()
    assert output.location_problems(_registry()) == ()


def test_location_problems_are_reported() -> None:
    registry = _registry()
    location = f.make_code_location()

    def problems(**kw: Any) -> tuple[str, ...]:
        output = CodeInvestigationOutput(
            relevant_locations=(f.make_code_location(**kw),),
            retrieval_status=RetrievalStatus.SUCCESS,
        )
        return output.location_problems(registry)

    assert "unknown evidence" in problems(evidence_id="ev_" + "0" * 24)[0]
    assert "different" not in problems()
    assert "path differs" in problems(path="src/Other.java")[0]
    assert "outside" in problems(start_line=1, end_line=5)[0]
    assert "outside" in problems(start_line=42, end_line=60)[0]
    assert location.start_line == 40  # the default location is inside lines 40 to 44


def test_a_location_citing_non_code_evidence_is_a_problem() -> None:
    log_item = f.log_evidence_item()
    output = CodeInvestigationOutput(
        relevant_locations=(f.make_code_location(evidence_id=log_item.evidence_id),),
        retrieval_status=RetrievalStatus.SUCCESS,
    )
    assert "not code" in output.location_problems({log_item.evidence_id: log_item})[0]


def test_an_empty_registry_flags_every_location() -> None:
    output = f.make_code_investigation_output()
    assert len(output.location_problems({})) == len(output.relevant_locations)


# --------------------------------------------------------------------------- 5. fix additions
def test_no_direct_evidence_only_fits_an_unverified_possibility() -> None:
    ok = f.make_fix_recommendation(
        status=EpistemicStatus.UNVERIFIED_POSSIBILITY, citations=(), no_direct_evidence=True
    )
    assert ok.no_direct_evidence
    with pytest.raises(ValidationError, match="unverified_possibility"):
        f.make_fix_recommendation(no_direct_evidence=True)  # hypothesis
    with pytest.raises(ValidationError, match="supports"):
        f.make_fix_recommendation(
            status=EpistemicStatus.UNVERIFIED_POSSIBILITY, no_direct_evidence=True
        )  # default citation supports
    context = (Citation(evidence_id=f.log_evidence_item().evidence_id, role=CitationRole.CONTEXT),)
    assert f.make_fix_recommendation(
        status=EpistemicStatus.UNVERIFIED_POSSIBILITY, citations=context, no_direct_evidence=True
    )


def test_insufficient_evidence_excludes_evidence_backed_fixes() -> None:
    with pytest.raises(ValidationError, match="evidence_backed"):
        FixRecommendationOutput(
            evidence_backed=(f.make_fix_recommendation(),),
            insufficient_evidence=True,
            evidence_needed=("a code reference",),
        )
    out = FixRecommendationOutput(insufficient_evidence=True, evidence_needed=("a code reference",))
    assert out.evidence_needed == ("a code reference",)


def test_unsupported_conclusion_is_not_an_epistemic_status_anywhere() -> None:
    for model in (InvestigationFinding, FixRecommendation, RootCause):
        field = model.model_fields["status"]
        assert field.annotation is EpistemicStatus
    with pytest.raises(ValidationError):
        f.make_fix_recommendation(status="unsupported_conclusion")
    with pytest.raises(ValidationError):
        f.make_log_finding(status="unsupported_conclusion")


@settings(max_examples=100)
@given(output=strat.fix_recommendation_outputs())
def test_fix_output_invariants_hold_for_every_valid_output(output: FixRecommendationOutput) -> None:
    """Contract-level part of property 21."""
    everything = (*output.evidence_backed, *output.unverified)
    assert all(len(r.verification_steps) >= 1 for r in everything)
    assert all(r.status is not EpistemicStatus.CONFIRMED_OBSERVATION for r in output.unverified)
    assert all(
        r.status is not EpistemicStatus.CONFIRMED_OBSERVATION for r in output.evidence_backed
    )
    assert all(
        r.status is EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
        and any(c.role is CitationRole.SUPPORTS for c in r.citations)
        for r in output.evidence_backed
    )
    assert all(
        r.status is EpistemicStatus.UNVERIFIED_POSSIBILITY and r.no_direct_evidence
        for r in output.unverified
    )
    if output.insufficient_evidence:
        assert output.evidence_needed
        assert not output.evidence_backed


@settings(max_examples=100)
@given(absent=st.lists(st.sampled_from(FIX_INPUT_NAMES), unique=True))
def test_fix_input_can_be_built_with_any_inputs_absent(absent: list[Any]) -> None:
    """Contract-level part of property 22, using only shared contracts."""
    value = f.make_fix_recommendation_input(absent=absent)
    assert set(value.absent_inputs()) == set(absent)
    assert FixRecommendationInput.model_validate_json(value.model_dump_json()) == value


# --------------------------------------------------------------------------- 6. Code RAG support
@pytest.mark.parametrize(
    "model", [protocols.CodeLookupQuery, protocols.IndexBuildResult, protocols.SourceFileInfo]
)
def test_code_rag_support_contracts_do_not_depend_on_knowledge_types(model: type) -> None:
    for name, field in model.model_fields.items():  # type: ignore[attr-defined]
        assert "Knowledge" not in repr(field.annotation), name
    assert "knowledge" not in model.__module__


def test_code_rag_support_contracts_work_with_shared_types_only() -> None:
    query = protocols.CodeLookupQuery(
        repository=f.REPOSITORY, commit_sha=f.COMMIT_SHA, class_name="OrderService"
    )
    result = protocols.IndexBuildResult(
        repository=f.REPOSITORY,
        commit_sha=f.COMMIT_SHA,
        index_version="v1",
        embedding_model="BAAI/bge-small-en-v1.5",
        chunk_count=3,
        built=True,
    )
    info = protocols.SourceFileInfo(path="a/B.java", size_bytes=10)
    for value in (query, result, info):
        assert type(value).model_validate_json(value.model_dump_json()) == value


# --------------------------------------------------------------------------- 7. ProcessedLog
def test_processed_log_keeps_the_normalized_line_index() -> None:
    log = f.make_processed_log()
    assert log.line_index[0] == 101
    assert log.normalized_line_of(120) == 20
    assert log.normalized_line_of(5) is None
    assert log.line_count == len(log.line_index)
    assert ProcessedLog.model_validate_json(log.model_dump_json()) == log


def test_every_segment_maps_back_to_original_lines() -> None:
    log = f.make_processed_log()
    for seg in log.segments:
        assert log.normalized_line_of(seg.start_line) is not None
        assert log.normalized_line_of(seg.end_line) is not None
        assert seg.log_ref.start_line == seg.start_line
        assert seg.log_ref.end_line == seg.end_line


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"line_count": 59}, "line_count"),
        ({"line_index": (3, 2, 1, *range(130, 187)), "line_count": 60}, "increasing"),
        ({"line_index": tuple(range(1, 61))}, "appear in line_index"),
    ],
)
def test_processed_log_rejects_inconsistent_indexes(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        f.make_processed_log(**overrides)


def test_line_count_alone_is_not_enough() -> None:
    with pytest.raises(ValidationError, match="line_count"):
        f.make_processed_log(line_index=())


# --------------------------------------------------------------------------- 8. jobs
def test_workflow_job_represents_every_outcome() -> None:
    for conclusion in ("success", "failure", "cancelled", "skipped", None):
        job = f.make_workflow_job(conclusion=conclusion)
        assert job.conclusion == conclusion
        assert job.is_failure is (conclusion == "failure")
    queued = f.make_workflow_job(
        status="queued", conclusion=None, started_at=None, completed_at=None
    )
    assert queued.status == "queued"


def test_a_failed_job_is_built_only_from_a_failing_workflow_job() -> None:
    failed = FailedJob.from_workflow_job(f.make_workflow_job())
    assert failed.conclusion == "failure"
    assert [s.name for s in failed.failed_steps] == ["Run mvn test"]
    assert failed.job_id == f.JOB_ID
    assert failed.run_id == f.RUN_ID
    for conclusion in ("success", "cancelled", "skipped", None):
        with pytest.raises(ValueError, match="did not fail"):
            FailedJob.from_workflow_job(f.make_workflow_job(conclusion=conclusion))


def test_failed_job_cannot_carry_a_non_failure_conclusion() -> None:
    with pytest.raises(ValidationError):
        f.make_failed_job(conclusion="success")
    assert f.make_failed_job().conclusion == "failure"


def test_list_jobs_returns_all_jobs_and_the_collector_filters_failures() -> None:
    jobs = (
        f.make_workflow_job(job_id=1, conclusion="success"),
        f.make_workflow_job(job_id=2, conclusion="failure"),
        f.make_workflow_job(job_id=3, conclusion="cancelled"),
        f.make_workflow_job(job_id=4, conclusion="skipped"),
        f.make_workflow_job(job_id=5, conclusion="failure"),
    )
    client = FakeGitHubClient(jobs={f.RUN_ID: jobs})
    listed = client.list_jobs(f.REPOSITORY, f.RUN_ID)
    assert listed == jobs
    assert all(isinstance(j, WorkflowJob) for j in listed)
    failed = [FailedJob.from_workflow_job(j) for j in listed if j.is_failure]
    assert [j.job_id for j in failed] == [2, 5]


def test_job_steps_keep_their_own_conclusions() -> None:
    step = JobStep(name="Run", number=1, status="completed", conclusion="success")
    assert step.conclusion == "success"
    assert RateLimitedError  # imported to keep the error module part of the contract tests


# --------------------------------------------------------------------------- 10. permissive models
def test_claims_that_break_the_evidence_rules_can_still_be_constructed() -> None:
    """The validator, not construction, rejects these. The models only enforce structure."""
    ghost = "ev_" + "9" * 24
    confirmed_without_support = InvestigationFinding(
        finding_id="f1",
        job_id=1,
        source=SourceType.LOG,
        statement="s",
        status=EpistemicStatus.CONFIRMED_OBSERVATION,
        produced_by="log_analysis",
    )
    citing_a_ghost = f.make_log_finding(
        citations=(Citation(evidence_id=ghost, role=CitationRole.SUPPORTS, observed_excerpt="x"),)
    )
    hypothesis_without_support = f.make_root_cause(
        citations=(Citation(evidence_id=ghost, role=CitationRole.CONTEXT),)
    )
    unsupported_hypothesis_fix = f.make_fix_recommendation(citations=())
    confirmed_root_cause = f.make_root_cause(
        status=EpistemicStatus.CONFIRMED_OBSERVATION, support_level=SupportLevel.NONE, citations=()
    )
    for claim in (
        confirmed_without_support,
        citing_a_ghost,
        hypothesis_without_support,
        unsupported_hypothesis_fix,
        confirmed_root_cause,
    ):
        assert type(claim).model_validate_json(claim.model_dump_json()) == claim
