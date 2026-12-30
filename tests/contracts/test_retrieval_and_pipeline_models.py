"""Unit tests for the retrieval and pipeline contracts (tasks 2.3, 2.5)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from buildsage.contracts.enums import (
    ClassificationOutcome,
    FailureCategory,
    RetrievalStatus,
    SourceType,
    SupportLevel,
)
from buildsage.contracts.evidence import CodeRef, KnowledgeRef
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import (
    ByteRange,
    CategoryCandidate,
    FailureClassification,
    LogSegment,
    MissingLog,
    PipelineLog,
    ProcessedLog,
    RepositoryRef,
)
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    CodeFilters,
    CodeResultMetadata,
    KnowledgeFilters,
    KnowledgeResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    RetrievalResult,
)
from buildsage.contracts.testing import factories as f

SHA = "ab" * 32
NOW = datetime(2025, 1, 1, tzinfo=UTC)


# --------------------------------------------------------------------------- retrieval
def _code_result(**kw: Any) -> RetrievalResult:
    values: dict[str, Any] = {
        "result_id": "c1",
        "source_type": SourceType.CODE,
        "content": "code",
        "evidence_ref": CodeRef(
            repository="acme/app", commit_sha="abcdef1", path="A.java", start_line=1, end_line=2
        ),
        "relevance": 0.8,
        "rank": 1,
        "metadata": CodeResultMetadata(
            chunk_id="c1",
            repository="acme/app",
            commit_sha="abcdef1",
            path="A.java",
            chunk_kind="method",
            start_line=1,
            end_line=2,
            is_test=False,
        ),
    }
    return RetrievalResult(**{**values, **kw})


def _response(**kw: Any) -> RetrievalResponse:
    values: dict[str, Any] = {
        "status": RetrievalStatus.SUCCESS,
        "results": (_code_result(),),
        "query_echo": RetrievalQuery(text="q", top_k=3),
        "embedding_model": "m",
        "index_version": "v1",
        "thresholds_applied": AppliedThresholds(top_k=3),
    }
    return RetrievalResponse(**{**values, **kw})


def test_a_result_cannot_be_built_without_a_reference() -> None:
    values = _code_result().model_dump()
    values.pop("evidence_ref")
    with pytest.raises(ValidationError, match="evidence_ref"):
        RetrievalResult(**values)
    values["evidence_ref"] = None
    with pytest.raises(ValidationError):
        RetrievalResult(**values)


def test_result_reference_and_metadata_must_match_the_source_type() -> None:
    with pytest.raises(ValidationError, match="evidence_ref kind"):
        _code_result(evidence_ref=KnowledgeRef(doc_id="d"))
    with pytest.raises(ValidationError, match="source_type"):
        _code_result(source_type=SourceType.KNOWLEDGE)
    with pytest.raises(ValidationError, match="never log"):
        _code_result(source_type=SourceType.LOG)
    with pytest.raises(ValidationError, match="metadata kind"):
        _code_result(
            metadata=KnowledgeResultMetadata(doc_id="d", doc_type="doc"),
        )


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_relevance_is_between_zero_and_one(bad: float) -> None:
    with pytest.raises(ValidationError):
        _code_result(relevance=bad)


def test_all_four_statuses_exist_and_are_usable() -> None:
    assert {s.value for s in RetrievalStatus} == {
        "success",
        "no_relevant_results",
        "low_confidence",
        "error",
    }
    assert _response().status is RetrievalStatus.SUCCESS
    assert _response(
        status=RetrievalStatus.LOW_CONFIDENCE,
        thresholds_applied=AppliedThresholds(top_k=3, tau_rel=0.1, tau_conf=0.9),
    )
    empty = _response(
        status=RetrievalStatus.NO_RELEVANT_RESULTS, results=(), omitted_without_reference=2
    )
    assert empty.omitted_without_reference == 2
    err = _response(
        status=RetrievalStatus.ERROR,
        results=(),
        embedding_model=None,
        index_version=None,
        error=ErrorInfo(code="index.corrupted", message="m", component="index", retryable=False),
    )
    assert err.error is not None


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": RetrievalStatus.NO_RELEVANT_RESULTS},  # has results
        {"status": RetrievalStatus.SUCCESS, "results": ()},  # empty success
        {"status": RetrievalStatus.ERROR, "results": (), "embedding_model": None},  # no error info
        {
            "error": ErrorInfo(code="x", message="m", component="c", retryable=False)
        },  # error w/o status
        {"embedding_model": None},
        {"index_version": None},
        {"results": (_code_result(rank=2),)},
        {"results": (_code_result(), _code_result(rank=2, relevance=0.9))},  # unsorted
        {
            "results": (_code_result(), _code_result(rank=2, result_id="c1", relevance=0.5))
        },  # dup id
        {"thresholds_applied": AppliedThresholds(top_k=3, tau_rel=0.9)},  # result below threshold
        {"omitted_without_reference": -1},
    ],
)
def test_response_invariants_are_enforced(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _response(**overrides)


def test_more_results_than_top_k_is_rejected() -> None:
    results = tuple(
        _code_result(result_id=f"c{i}", rank=i, relevance=1 - i / 10) for i in (1, 2, 3)
    )
    with pytest.raises(ValidationError, match="top_k"):
        _response(results=results, query_echo=RetrievalQuery(text="q", top_k=2))


def test_threshold_order_is_checked_and_there_are_no_default_thresholds() -> None:
    with pytest.raises(ValidationError, match="tau_conf"):
        AppliedThresholds(top_k=1, tau_rel=0.8, tau_conf=0.2)
    defaults = AppliedThresholds(top_k=5)
    assert defaults.tau_rel is None
    assert defaults.tau_conf is None
    assert RetrievalQuery(text="x").min_relevance is None


def test_query_validation() -> None:
    with pytest.raises(ValidationError):
        RetrievalQuery(text="   ")
    with pytest.raises(ValidationError):
        RetrievalQuery(text="x", top_k=0)
    with pytest.raises(ValidationError):
        RetrievalQuery(text="x", min_relevance=2.0)


def test_filters_are_a_tagged_union() -> None:
    q = RetrievalQuery(text="x", filters=KnowledgeFilters(categories=(FailureCategory.UNIT_TEST,)))
    again = RetrievalQuery.model_validate_json(q.model_dump_json())
    assert isinstance(again.filters, KnowledgeFilters)
    q2 = RetrievalQuery(text="x", filters=CodeFilters(is_test=True))
    assert isinstance(RetrievalQuery.model_validate_json(q2.model_dump_json()).filters, CodeFilters)


# --------------------------------------------------------------------------- pipeline
def test_repository_ref_parse_and_validation() -> None:
    ref = RepositoryRef.parse("acme/order-service")
    assert (ref.owner, ref.name, ref.full_name) == ("acme", "order-service", "acme/order-service")
    for bad in ("acme", "acme/", "/x", "a/b/c", "a b/c", "acme/..", "acme/.", "-" * 40 + "/x", ""):
        with pytest.raises(ValidationError):
            RepositoryRef.parse(bad)
    with pytest.raises(ValidationError, match="full_name"):
        RepositoryRef(owner="a", name="b", full_name="a/c")


def test_workflow_run_requires_ordered_aware_timestamps() -> None:
    f.make_workflow_run()
    with pytest.raises(ValidationError, match="updated_at"):
        f.make_workflow_run(created_at=NOW, updated_at=NOW - timedelta(seconds=1))
    with pytest.raises(ValidationError):
        f.make_workflow_run(created_at=datetime(2025, 1, 1))  # naive


def test_failed_job_time_order() -> None:
    with pytest.raises(ValidationError, match="completed_at"):
        f.make_failed_job(started_at=NOW, completed_at=NOW - timedelta(seconds=1))


def test_pipeline_log_truncation_rules() -> None:
    base: dict[str, Any] = {
        "run_id": 1,
        "job_id": 1,
        "storage_key": "k",
        "sha256": SHA,
        "size_bytes": 100,
        "fetched_at": NOW,
    }
    PipelineLog(**base)
    PipelineLog(**base, truncated=True, kept_ranges=(ByteRange(start=0, end=10),))
    with pytest.raises(ValidationError, match="kept_ranges"):
        PipelineLog(**base, truncated=True)
    with pytest.raises(ValidationError, match="kept_ranges"):
        PipelineLog(**base, kept_ranges=(ByteRange(start=0, end=10),))
    with pytest.raises(ValidationError, match="within"):
        PipelineLog(**base, truncated=True, kept_ranges=(ByteRange(start=0, end=101),))
    with pytest.raises(ValidationError):
        ByteRange(start=5, end=5)


def test_missing_log_reasons() -> None:
    for reason in ("expired", "unavailable", "empty", "error"):
        assert MissingLog(job_id=1, reason=reason).reason == reason  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MissingLog(job_id=1, reason="lost")  # type: ignore[arg-type]


def test_log_segment_id_is_the_evidence_id_of_its_reference() -> None:
    seg = f.make_log_segment()
    assert seg.segment_id == f.log_evidence_item().evidence_id
    assert seg.to_evidence_item().content == seg.text
    data = seg.model_dump()
    with pytest.raises(ValidationError, match="segment_id"):
        LogSegment(**{**data, "segment_id": "ev_" + "0" * 24})
    with pytest.raises(ValidationError, match="end_line"):
        f.make_log_segment(start_line=5, end_line=4)


def test_processed_log_rules() -> None:
    seg = f.make_log_segment()
    ok = f.make_processed_log()
    assert ok.segments == (seg,)
    assert ok.line_count == len(ok.line_index) == 60
    empty: dict[str, Any] = {"run_id": 1, "job_id": 1, "log_sha256": SHA, "line_count": 0}
    ProcessedLog(status="no_segments", reason="empty log", **empty)
    with pytest.raises(ValidationError, match="no_segments"):
        f.make_processed_log(status="no_segments")
    with pytest.raises(ValidationError, match="no_segments"):
        ProcessedLog(status="ok", **empty)
    with pytest.raises(ValidationError, match="belong"):
        f.make_processed_log(job_id=999)
    with pytest.raises(ValidationError, match="belong"):
        f.make_processed_log(run_id=999)


def _classification(**kw: Any) -> FailureClassification:
    values: dict[str, Any] = {
        "job_id": 1,
        "outcome": ClassificationOutcome.CLASSIFIED,
        "category": FailureCategory.UNIT_TEST,
        "support_level": SupportLevel.STRONG,
        "rationale": "r",
    }
    return FailureClassification(**{**values, **kw})


def test_classification_rules() -> None:
    assert _classification().categories == (FailureCategory.UNIT_TEST,)
    ambiguous = _classification(
        outcome=ClassificationOutcome.AMBIGUOUS,
        category=None,
        candidates=(
            CategoryCandidate(category=FailureCategory.UNIT_TEST),
            CategoryCandidate(category=FailureCategory.CONFIG_ENV),
        ),
        support_level=SupportLevel.WEAK,
    )
    assert set(ambiguous.categories) == {FailureCategory.UNIT_TEST, FailureCategory.CONFIG_ENV}
    for outcome in (ClassificationOutcome.UNSUPPORTED, ClassificationOutcome.UNCLASSIFIED):
        assert _classification(outcome=outcome, category=None, support_level=SupportLevel.NONE)
    with pytest.raises(ValidationError, match="category"):
        _classification(category=None)
    with pytest.raises(ValidationError, match="category"):
        _classification(outcome=ClassificationOutcome.AMBIGUOUS)
    with pytest.raises(ValidationError, match="two distinct"):
        _classification(
            outcome=ClassificationOutcome.AMBIGUOUS,
            category=None,
            candidates=(CategoryCandidate(category=FailureCategory.UNIT_TEST),),
        )
    with pytest.raises(ValidationError, match="no candidates"):
        _classification(
            outcome=ClassificationOutcome.UNCLASSIFIED,
            category=None,
            candidates=(CategoryCandidate(category=FailureCategory.UNIT_TEST),),
        )
    with pytest.raises(ValidationError, match="duplicate"):
        _classification(evidence_ids=("ev_" + "a" * 24, "ev_" + "a" * 24))


def test_a_category_outside_the_five_mvp_categories_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _classification(category="network_failure")
