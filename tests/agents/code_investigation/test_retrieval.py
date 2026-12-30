"""Tests for the Code Retrieval Component (task 15.1)."""

from __future__ import annotations

import shutil
from functools import cache
from pathlib import Path

import pytest

from buildsage.agents.code_investigation.retrieval import (
    CodeRetrievalConfig,
    RetrievalPlan,
    combine_status,
    parse_symbol,
    plan_queries,
    run_plan,
    sanitize_text,
)
from buildsage.agents.log_analysis.prepare import prepare
from buildsage.code_rag.chunking import chunk_file
from buildsage.code_rag.filtering import FileFilter
from buildsage.code_rag.metadata import build_chunk_record
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.common.errors import BuildSageError
from buildsage.contracts.enums import (
    ClassificationOutcome,
    FailureCategory,
    RetrievalStatus,
    SupportLevel,
)
from buildsage.contracts.evidence import CodeRef, derive_evidence_id
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import FailureClassification, LogFacts, RepositoryRef
from buildsage.contracts.protocols import CodeLookupQuery
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    CodeFilters,
    RetrievalQuery,
    RetrievalResponse,
    RetrievalResult,
)
from buildsage.contracts.testing.stub_retrievers import CorpusEntry, StubCodeRetriever
from tests.agents.log_analysis.test_prepare import _inputs
from tests.datasets.test_dev_a_dataset import apply_unified_diff

DATASET = Path(__file__).resolve().parents[3] / "datasets" / "dev_a"
REPO = RepositoryRef.parse("acme/orders")
SHA = "abc1234def5678"
OTHER_SHA = "def5678abc1234"
NPE = "unit_test_npe_null_customer"
ORDER_SERVICE = "src/main/java/com/example/orders/service/OrderService.java"


# ------------------------------------------------------------------------------------- helpers
@cache
def _scenario(name: str) -> tuple[LogFacts, FailureClassification]:
    payload = next(iter(_inputs(name).values()))
    return prepare(payload, budget=1_000_000).facts, payload.classification


def _plan(name: str, config: CodeRetrievalConfig | None = None) -> RetrievalPlan:
    facts, classification = _scenario(name)
    return plan_queries(facts, classification, repository=REPO, commit_sha=SHA, config=config)


def _classification(category: FailureCategory) -> FailureClassification:
    return FailureClassification(
        job_id=1,
        outcome=ClassificationOutcome.CLASSIFIED,
        category=category,
        support_level=SupportLevel.STRONG,
        rationale="test",
    )


def _corpus(tmp_path: Path, scenario: str | None, commit: str = SHA) -> list[CorpusEntry]:
    app = tmp_path / "app"
    shutil.copytree(DATASET / "java_app", app)
    if scenario:
        diff = (DATASET / "scenarios" / scenario / "patch.diff").read_text(encoding="utf-8")
        apply_unified_diff(app, diff)
    included = FileFilter().filter(LocalDirectorySource(REPO, commit, app)).included
    entries: list[CorpusEntry] = []
    for file in included:
        for chunk in chunk_file(file):
            record = build_chunk_record(
                chunk, repository=REPO, commit_sha=commit, embedding_model="m", index_version="v"
            )
            entries.append(
                CorpusEntry(
                    entry_id=record.chunk_id,
                    content=record.text,
                    evidence_ref=record.code_ref,
                    metadata=record.metadata,
                )
            )
    return entries


def _labels(plan: RetrievalPlan) -> list[str]:
    return [q.label for q in plan.queries]


def _filters(query: RetrievalQuery) -> CodeFilters:
    assert isinstance(query.filters, CodeFilters)
    return query.filters


def _by_label(plan: RetrievalPlan, label: str) -> RetrievalQuery:
    return next(q.query for q in plan.queries if q.label == label)


def _response(
    status: RetrievalStatus, results: tuple[RetrievalResult, ...] = ()
) -> RetrievalResponse:
    failed = status is RetrievalStatus.ERROR
    return RetrievalResponse(
        status=status,
        results=results,
        query_echo=RetrievalQuery(text="x"),
        embedding_model=None if failed else "m",
        index_version=None if failed else "v",
        thresholds_applied=AppliedThresholds(top_k=5),
        error=ErrorInfo(code="x.failed", message="boom", component="test", retryable=False)
        if failed
        else None,
    )


class _FixedLookup:
    """A ``CodeLookup`` that answers every query with one scripted response."""

    def __init__(self, response: RetrievalResponse) -> None:
        self._response = response

    def lookup(self, query: CodeLookupQuery) -> RetrievalResponse:
        return self._response


# ------------------------------------------------------------------------------------- planning
def test_npe_plan_has_lookups_and_split_semantic_queries() -> None:
    plan = _plan(NPE)
    lookups = [(p.query.class_name, p.query.method_name, p.query.path) for p in plan.lookups]
    assert ("OrderService", "createOrder", None) in lookups
    assert ("OrderServiceTest", "createOrder_ShouldReturnOrder", None) in lookups
    assert (None, None, ORDER_SERVICE) in lookups
    # lambda frame maps to its enclosing method; library frames are skipped
    assert not any("lambda" in (m or "") for _, m, _ in lookups)
    assert not any(c in {"Method", "ArrayList", "AssertThrows"} for c, _, _ in lookups)
    assert len(lookups) == len(set(lookups))
    assert _labels(plan)[:2] == ["semantic:production", "semantic:test"]
    assert _filters(_by_label(plan, "semantic:production")).is_test is False
    assert _filters(_by_label(plan, "semantic:test")).is_test is True
    assert "NullPointerException" in _by_label(plan, "semantic:production").text
    assert "createOrder_ShouldReturnOrder" in _by_label(plan, "semantic:test").text


@pytest.mark.parametrize(
    "name",
    [
        NPE,
        "missing_dependency_artifact_not_found",
        "docker_build_bad_base_image_tag",
        "config_env_missing_db_url",
        "compilation_build_missing_semicolon",
        "ambiguous_commons_lang3_removed",
    ],
)
def test_every_query_is_pinned_to_the_snapshot(name: str) -> None:
    plan = _plan(name)
    assert plan.repository == REPO.full_name
    assert plan.commit_sha == SHA
    for item in plan.lookups:
        assert (item.query.repository, item.query.commit_sha) == (REPO, SHA)
    for planned in plan.queries:
        f = _filters(planned.query)
        assert (f.repository, f.commit_sha) == (REPO.full_name, SHA)


def test_missing_dependency_targets_build_files() -> None:
    query = _by_label(_plan("missing_dependency_artifact_not_found"), "category:missing_dependency")
    assert _filters(query).chunk_kinds == ("build",)
    assert "commons-lang3-utils" in query.text
    assert "pom.xml" in query.text


def test_docker_targets_container_files() -> None:
    query = _by_label(_plan("docker_build_bad_base_image_tag"), "category:docker_build")
    assert _filters(query).chunk_kinds == ("container",)
    assert "maven:3.9-eclipse-temurin-99" in query.text


def test_config_env_targets_properties_and_config_classes() -> None:
    plan = _plan("config_env_missing_db_url")
    files = _by_label(plan, "category:config_env:files")
    classes = _by_label(plan, "category:config_env:classes")
    assert _filters(files).chunk_kinds == ("config",)
    assert "DB_URL" in files.text
    assert "DB_URL" in classes.text
    assert _filters(classes).is_test is False


def test_compilation_looks_up_the_javac_path() -> None:
    plan = _plan("compilation_build_missing_semicolon")
    assert any(p.query.path == ORDER_SERVICE for p in plan.lookups)
    assert _filters(_by_label(plan, "category:compilation_build")).path_prefix == ORDER_SERVICE


def test_ambiguous_classification_queries_every_candidate() -> None:
    plan = _plan("ambiguous_commons_lang3_removed")
    assert set(plan.categories) == {
        FailureCategory.COMPILATION_BUILD,
        FailureCategory.MISSING_DEPENDENCY,
    }
    assert {"category:missing_dependency", "category:compilation_build"} <= set(_labels(plan))


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("com.example.A.run", ("com/example", "A", "A", "run")),
        ("com.example.Outer$Inner.go", ("com/example", "Outer", "Inner", "go")),
        ("com.example.Outer$1.go", ("com/example", "Outer", "Outer", "go")),
        ("com.example.A.lambda$work$0", ("com/example", "A", "A", "work")),
        ("com.example.A.lambda$new$0", ("com/example", "A", "A", None)),
        ("com.example.A.<init>", ("com/example", "A", "A", None)),
        ("com.example.A$$EnhancerBySpring$$1.run", ("com/example", "A", "A", "run")),
        (
            "OrderServiceTest.createOrder_X",
            (None, "OrderServiceTest", "OrderServiceTest", "createOrder_X"),
        ),
    ],
)
def test_parse_symbol(symbol: str, expected: tuple[str | None, str, str, str | None]) -> None:
    parsed = parse_symbol(symbol)
    assert parsed is not None
    assert (
        parsed.package_path,
        parsed.outer_class,
        parsed.class_name,
        parsed.method_name,
    ) == expected


def test_parse_symbol_rejects_junk() -> None:
    assert parse_symbol("") is None
    assert parse_symbol("com.example") is None


def test_lookups_are_bounded_and_deduplicated() -> None:
    plan = _plan(NPE, CodeRetrievalConfig(max_lookups=2, max_semantic_queries=1))
    assert len(plan.lookups) == 2
    assert len(plan.queries) == 1


def test_query_text_is_capped_and_stripped() -> None:
    facts = LogFacts(
        exception_type="java.lang.IllegalStateException",
        message="boom\x00\x1b[31m\u202e line\n\tbreak " + "x" * 3900,
    )
    plan = plan_queries(
        facts,
        _classification(FailureCategory.UNIT_TEST),
        repository=REPO,
        commit_sha=SHA,
        config=CodeRetrievalConfig(max_query_length=60),
    )
    assert plan.queries
    for planned in plan.queries:
        text = planned.query.text
        assert len(text) <= 60
        assert not any(ord(c) < 32 or ord(c) == 0x7F or c == "\u202e" for c in text)
        assert "  " not in text
    assert sanitize_text("a\x00b\r\nc", 10) == "a b c"


def test_plan_is_deterministic() -> None:
    assert _plan(NPE) == _plan(NPE)
    assert _plan("config_env_missing_db_url") == _plan("config_env_missing_db_url")


def test_empty_facts_give_an_empty_plan() -> None:
    plan = plan_queries(
        LogFacts(),
        _classification(FailureCategory.UNIT_TEST),
        repository=REPO,
        commit_sha=SHA,
    )
    assert plan.lookups == ()
    assert plan.queries == ()


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="top_k"):
        CodeRetrievalConfig(top_k=0)


# ------------------------------------------------------------------------------------- execution
def test_npe_location_is_found_with_the_stub(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    outcome = run_plan(_plan(NPE), stub, stub)
    assert outcome.status is RetrievalStatus.SUCCESS
    assert outcome.errors == ()
    assert outcome.dropped == ()
    assert outcome.not_found_lookups == ()
    assert len(outcome.evidence) == len(outcome.results)
    hits = [
        r
        for r in outcome.results
        if r.result.evidence_ref.kind == "code"
        and isinstance(r.result.evidence_ref, CodeRef)
        and r.result.evidence_ref.path == ORDER_SERVICE
        and r.result.evidence_ref.start_line <= 27
        and r.result.evidence_ref.end_line >= 23
    ]
    assert hits
    assert all(r.origin == "lookup" for r in hits)
    assert {e.registered_by for e in outcome.evidence} == {"code_retrieval"}
    assert [e.evidence_id for e in outcome.evidence] == [
        derive_evidence_id(r.reference) for r in outcome.results
    ]


def test_chunks_found_twice_appear_once_with_the_lookup_origin(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    outcome = run_plan(_plan(NPE), stub, stub)
    ids = [r.chunk_id for r in outcome.results]
    assert len(ids) == len(set(ids))
    assert sum(q.result_count for q in outcome.per_query) > len(ids)
    semantic_only = {r.chunk_id for r in outcome.results if r.origin != "lookup"}
    lookup_ids = {r.chunk_id for r in outcome.results if r.origin == "lookup"}
    assert lookup_ids
    assert not semantic_only & lookup_ids
    first_lookup = outcome.results[0]
    assert first_lookup.origin == "lookup"
    assert first_lookup.relevance == 1.0


def test_per_query_status_is_kept(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    plan = _plan(NPE)
    outcome = run_plan(plan, stub, stub)
    assert [q.kind for q in outcome.per_query[: len(plan.lookups)]] == ["lookup"] * len(
        plan.lookups
    )
    assert len(outcome.per_query) == len(plan.lookups) + len(plan.queries)


def test_lookups_for_missing_locations_are_recorded(tmp_path: Path) -> None:
    corpus = [
        e for e in _corpus(tmp_path, NPE) if getattr(e.evidence_ref, "path", "") != ORDER_SERVICE
    ]
    stub = StubCodeRetriever(corpus)
    outcome = run_plan(_plan(NPE), stub, stub)
    assert outcome.status is RetrievalStatus.SUCCESS  # the test file and others are still found
    origins = [n.origin for n in outcome.not_found_lookups]
    assert any("OrderService.createOrder" in o and "OrderServiceTest" not in o for o in origins)
    missing = next(n for n in outcome.not_found_lookups if "OrderService.java:25" in n.origin)
    assert any(q.path == ORDER_SERVICE for q in missing.queries)
    assert any(q.class_name == "OrderService" for q in missing.queries)


def test_wrong_snapshot_results_are_dropped_and_recorded(tmp_path: Path) -> None:
    other = StubCodeRetriever(_corpus(tmp_path, NPE, commit=OTHER_SHA))
    # Stub filters by commit, so craft responses that leak the other snapshot's chunks.
    leak = other.lookup(CodeLookupQuery(repository=REPO, commit_sha=OTHER_SHA, path=ORDER_SERVICE))
    assert leak.results
    scripted = StubCodeRetriever(scripted_responses=[leak])
    outcome = run_plan(_plan(NPE), scripted, StubCodeRetriever(()))
    assert outcome.results == ()
    assert outcome.evidence == ()
    assert outcome.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert outcome.dropped
    assert {d.reason for d in outcome.dropped} == {"wrong_snapshot"}


def test_stub_corpus_for_another_commit_yields_nothing(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE, commit=OTHER_SHA))
    outcome = run_plan(_plan(NPE), stub, stub)
    assert outcome.results == ()
    assert outcome.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert outcome.not_found_lookups


def test_error_mode_reports_error_and_every_failed_call() -> None:
    stub = StubCodeRetriever(error=BuildSageError("index unavailable", code="index.unavailable"))
    plan = _plan(NPE)
    outcome = run_plan(plan, stub, stub)
    assert outcome.status is RetrievalStatus.ERROR
    assert len(outcome.errors) == len(plan.lookups) + len(plan.queries)
    assert outcome.not_found_lookups == ()
    assert all(q.status is RetrievalStatus.ERROR and q.error for q in outcome.per_query)


@pytest.fixture
def real_result(tmp_path: Path) -> tuple[RetrievalResult, RetrievalResult]:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    one = stub.lookup(CodeLookupQuery(repository=REPO, commit_sha=SHA, path=ORDER_SERVICE))
    two = stub.lookup(
        CodeLookupQuery(
            repository=REPO,
            commit_sha=SHA,
            path="src/test/java/com/example/orders/service/OrderServiceTest.java",
        )
    )
    return one.results[0], two.results[0]


@pytest.mark.parametrize(
    ("semantic", "expected"),
    [
        (["success"], RetrievalStatus.SUCCESS),
        (["low"], RetrievalStatus.LOW_CONFIDENCE),
        (["none"], RetrievalStatus.NO_RELEVANT_RESULTS),
        (["error"], RetrievalStatus.ERROR),
        (["error", "success"], RetrievalStatus.SUCCESS),
        (["low", "success"], RetrievalStatus.SUCCESS),
        (["success", "low"], RetrievalStatus.SUCCESS),
        (["error", "low"], RetrievalStatus.LOW_CONFIDENCE),
    ],
)
def test_status_mix_with_empty_lookups(
    real_result: tuple[RetrievalResult, RetrievalResult],
    semantic: list[str],
    expected: RetrievalStatus,
) -> None:
    first, second = real_result
    made = {
        "success": _response(RetrievalStatus.SUCCESS, (first,)),
        "low": _response(RetrievalStatus.LOW_CONFIDENCE, (second,)),
        "none": _response(RetrievalStatus.NO_RELEVANT_RESULTS),
        "error": _response(RetrievalStatus.ERROR),
    }
    plan = _plan(NPE, CodeRetrievalConfig(max_semantic_queries=len(semantic)))
    plan = RetrievalPlan(plan.repository, plan.commit_sha, (), plan.queries, plan.categories)
    assert len(plan.queries) == len(semantic)
    stub = StubCodeRetriever(scripted_responses=[made[s] for s in semantic])
    outcome = run_plan(plan, stub, stub)
    assert outcome.status is expected
    assert len(outcome.per_query) == len(semantic)
    assert len(outcome.errors) == semantic.count("error")


def test_confident_lookup_outranks_low_confidence_semantic(
    real_result: tuple[RetrievalResult, RetrievalResult],
) -> None:
    first, second = real_result
    plan = _plan(NPE, CodeRetrievalConfig(max_semantic_queries=1))
    stub = StubCodeRetriever(
        scripted_responses=[_response(RetrievalStatus.LOW_CONFIDENCE, (second,))]
    )
    lookup = _FixedLookup(_response(RetrievalStatus.SUCCESS, (first,)))
    outcome = run_plan(plan, stub, lookup)
    assert outcome.status is RetrievalStatus.SUCCESS
    assert [r.origin for r in outcome.results] == ["lookup", "semantic"]


def test_best_relevance_is_kept_with_the_earliest_origin(
    real_result: tuple[RetrievalResult, RetrievalResult],
) -> None:
    first, _ = real_result
    weaker = first.model_copy(update={"relevance": 0.4})
    plan = _plan(NPE, CodeRetrievalConfig(max_semantic_queries=1))
    stub = StubCodeRetriever(scripted_responses=[_response(RetrievalStatus.SUCCESS, (first,))])
    lookup = _FixedLookup(_response(RetrievalStatus.SUCCESS, (weaker,)))
    outcome = run_plan(plan, stub, lookup)
    assert len(outcome.results) == 1
    only = outcome.results[0]
    assert only.origin == "lookup"
    assert only.relevance == 1.0
    assert outcome.evidence[0].relevance == 1.0


@pytest.mark.parametrize(
    ("has_results", "confident", "error", "expected"),
    [
        (False, False, True, RetrievalStatus.ERROR),
        (False, False, False, RetrievalStatus.NO_RELEVANT_RESULTS),
        (True, False, True, RetrievalStatus.LOW_CONFIDENCE),
        (True, True, True, RetrievalStatus.SUCCESS),
        (True, True, False, RetrievalStatus.SUCCESS),
    ],
)
def test_combine_status(
    has_results: bool, confident: bool, error: bool, expected: RetrievalStatus
) -> None:
    assert (
        combine_status(has_results=has_results, any_confident=confident, any_error=error)
        is expected
    )


def test_run_is_deterministic(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    plan = _plan(NPE)
    assert run_plan(plan, stub, stub) == run_plan(plan, stub, stub)
