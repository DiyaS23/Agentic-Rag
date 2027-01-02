"""Pure routing functions (task 23.3)."""

from __future__ import annotations

from typing import Any

import pytest

from buildsage.common.errors import NotFoundError
from buildsage.contracts.enums import (
    ClassificationOutcome,
    FailureCategory,
    InvestigationStatus,
    SupportLevel,
)
from buildsage.contracts.pipeline import CategoryCandidate
from buildsage.contracts.testing.factories import (
    JOB_ID,
    code_evidence_item,
    make_failed_job,
    make_failure_classification,
    make_log_segment,
    make_processed_log,
    make_workflow_run,
)
from buildsage.orchestration import routing as r
from buildsage.orchestration.state import InvestigationState


def st(**kw: Any) -> InvestigationState:
    return InvestigationState(**kw)


JOBS = {JOB_ID: make_failed_job()}
PROCESSED = {JOB_ID: make_processed_log()}
NO_SEGMENTS = {JOB_ID: make_processed_log(status="no_segments", segments=())}


def cls(outcome: ClassificationOutcome) -> Any:
    if outcome is ClassificationOutcome.CLASSIFIED:
        return make_failure_classification()
    if outcome is ClassificationOutcome.AMBIGUOUS:
        cands = tuple(
            CategoryCandidate(category=c, evidence_ids=(make_log_segment().segment_id,))
            for c in (FailureCategory.UNIT_TEST, FailureCategory.CONFIG_ENV)
        )
        return make_failure_classification(outcome=outcome, category=None, candidates=cands)
    return make_failure_classification(
        outcome=outcome, category=None, support_level=SupportLevel.WEAK
    )


def test_validate_request_routing() -> None:
    assert r.route_after_validate_request(st()) == r.FETCH_RUN
    err = NotFoundError("x").to_error_info()
    assert r.route_after_validate_request(st(errors=(err,))) == r.FINALIZE_ERROR
    assert r.route_after_validate_request(st(status=InvestigationStatus.FAILED)) == r.FINALIZE_ERROR


def test_fetch_run_routing() -> None:
    assert r.route_after_fetch_run(st()) == r.FINALIZE_ERROR
    assert r.route_after_fetch_run(st(run=make_workflow_run())) == r.COLLECT_JOBS_AND_LOGS
    ok = make_workflow_run(conclusion="success")
    assert r.route_after_fetch_run(st(run=ok)) == r.FINALIZE_ERROR
    assert r.route_after_fetch_run(st(run=make_workflow_run(conclusion=None))) == r.FINALIZE_ERROR


def test_collect_routing() -> None:
    assert r.route_after_collect(st(jobs=JOBS)) == r.PREPROCESS_LOGS
    assert r.route_after_collect(st(jobs={})) == r.SYNTHESIZE_ROOT_CAUSES
    assert r.route_after_collect(st()) == r.SYNTHESIZE_ROOT_CAUSES


def test_classification_routing_needs_a_usable_log() -> None:
    base = {"jobs": JOBS, "classifications": {JOB_ID: cls(ClassificationOutcome.CLASSIFIED)}}
    assert r.route_after_classification(st(**base, processed=PROCESSED)) == r.ANALYZE_LOGS
    assert (
        r.route_after_classification(st(**base, processed=NO_SEGMENTS)) == r.SYNTHESIZE_ROOT_CAUSES
    )
    assert r.route_after_classification(st(**base)) == r.SYNTHESIZE_ROOT_CAUSES


@pytest.mark.parametrize(
    ("outcome", "branches"),
    [
        (ClassificationOutcome.CLASSIFIED, [r.INVESTIGATE_CODE, r.RETRIEVE_KNOWLEDGE]),
        (ClassificationOutcome.AMBIGUOUS, [r.INVESTIGATE_CODE, r.RETRIEVE_KNOWLEDGE]),
        (ClassificationOutcome.UNSUPPORTED, [r.INVESTIGATE_CODE]),
        (ClassificationOutcome.UNCLASSIFIED, [r.INVESTIGATE_CODE]),
    ],
)
def test_branches_by_outcome(outcome: ClassificationOutcome, branches: list[str]) -> None:
    state = st(jobs=JOBS, processed=PROCESSED, classifications={JOB_ID: cls(outcome)})
    assert r.route_to_evidence_branches(state) == branches


def test_missing_classification_counts_as_unclassified() -> None:
    state = st(jobs=JOBS, processed=PROCESSED)
    assert r.route_to_evidence_branches(state) == [r.INVESTIGATE_CODE]
    assert r.supported_jobs(state) == ()


def test_mixed_run_takes_the_full_path_and_nodes_skip_per_job() -> None:
    other = 3003
    jobs = {JOB_ID: make_failed_job(), other: make_failed_job(job_id=other)}
    processed = {
        JOB_ID: make_processed_log(),
        other: make_processed_log(job_id=other, segments=(make_log_segment(job_id=other),)),
    }
    classifications = {
        JOB_ID: cls(ClassificationOutcome.UNSUPPORTED),
        other: make_failure_classification(job_id=other),
    }
    state = st(jobs=jobs, processed=processed, classifications=classifications)
    assert r.supported_jobs(state) == (other,)
    assert r.route_to_evidence_branches(state) == [r.INVESTIGATE_CODE, r.RETRIEVE_KNOWLEDGE]


def test_route_to_fix() -> None:
    item = code_evidence_item()
    evidence = {item.evidence_id: item}
    supported = {
        "jobs": JOBS,
        "processed": PROCESSED,
        "classifications": {JOB_ID: cls(ClassificationOutcome.CLASSIFIED)},
    }
    assert r.route_to_fix(st(**supported, evidence=evidence)) == r.RECOMMEND_FIXES
    assert r.route_to_fix(st(**supported, evidence={})) == r.VALIDATE_EVIDENCE
    unsupported = {**supported, "classifications": {JOB_ID: cls(ClassificationOutcome.UNSUPPORTED)}}
    assert r.route_to_fix(st(**unsupported, evidence=evidence)) == r.VALIDATE_EVIDENCE
    assert r.route_to_fix(st(evidence=evidence)) == r.VALIDATE_EVIDENCE
