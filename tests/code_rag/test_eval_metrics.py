"""Unit and property tests for the code retrieval evaluation metrics (task 10.4, FR-21)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from evaluation.code_rag.metrics import (
    EvalQuery,
    ExpectedLocation,
    RetrievedLocation,
    evaluate,
    hit_at_k,
    is_false_positive,
    locations_match,
    parse_query_record,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieved_from_response,
)
from hypothesis import given
from hypothesis import strategies as st

from buildsage.contracts.enums import RetrievalStatus, SourceType
from buildsage.contracts.evidence import CodeRef
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    CodeResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    RetrievalResult,
)

QUERIES_FILE = Path(__file__).parents[2] / "datasets" / "dev_a" / "retrieval" / "queries.jsonl"
A = "src/A.java"
B = "src/B.java"


def exp(path: str, start: int, end: int) -> ExpectedLocation:
    return ExpectedLocation(path, start, end)


def got(path: str, start: int, end: int, rank: int, relevance: float = 0.9) -> RetrievedLocation:
    return RetrievedLocation(path, start, end, rank, relevance)


# --- matching --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("e_range", "r_range", "expected"),
    [
        ((10, 20), (20, 30), True),  # touching: one shared line
        ((10, 20), (21, 30), False),  # adjacent, no shared line
        ((10, 20), (15, 15), True),  # contained single line
        ((10, 20), (1, 10), True),  # one-line overlap at the start
        ((10, 20), (1, 9), False),
        ((10, 20), (5, 40), True),  # containing
    ],
)
def test_locations_match_overlap_cases(
    e_range: tuple[int, int], r_range: tuple[int, int], expected: bool
) -> None:
    assert locations_match(exp(A, *e_range), got(A, *r_range, 1)) is expected


def test_locations_match_requires_same_path() -> None:
    assert not locations_match(exp(A, 1, 10), got(B, 1, 10, 1))


@pytest.mark.parametrize("bad", [(0, 5), (5, 4), (-1, 3)])
def test_locations_match_rejects_invalid_ranges(bad: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="invalid line range"):
        locations_match(exp(A, *bad), got(A, 1, 5, 1))
    with pytest.raises(ValueError, match="invalid line range"):
        locations_match(exp(A, 1, 5), got(A, *bad, 1))


# --- per-query metrics -----------------------------------------------------------------------

EXPECTED = [exp(A, 10, 20), exp(B, 5, 8)]
RETRIEVED = [got(B, 100, 120, 1), got(A, 15, 25, 2), got(A, 200, 210, 3), got(B, 6, 7, 4)]


def test_recall_hand_computed() -> None:
    assert recall_at_k(EXPECTED, RETRIEVED, 1) == 0.0
    assert recall_at_k(EXPECTED, RETRIEVED, 2) == 0.5
    assert recall_at_k(EXPECTED, RETRIEVED, 4) == 1.0
    assert recall_at_k(EXPECTED, RETRIEVED, 50) == 1.0  # k larger than the results


def test_precision_hand_computed() -> None:
    assert precision_at_k(EXPECTED, RETRIEVED, 1) == 0.0
    assert precision_at_k(EXPECTED, RETRIEVED, 2) == 0.5
    assert precision_at_k(EXPECTED, RETRIEVED, 4) == 0.5
    # denominator is min(k, len(retrieved)) = 4
    assert precision_at_k(EXPECTED, RETRIEVED, 50) == 0.5


def test_reciprocal_rank_hand_computed() -> None:
    assert reciprocal_rank(EXPECTED, RETRIEVED, 5) == 0.5
    assert reciprocal_rank(EXPECTED, RETRIEVED, 1) == 0.0  # first hit is beyond k
    assert reciprocal_rank(EXPECTED, [got(A, 10, 10, 1)], 3) == 1.0


def test_results_are_ordered_by_rank_not_input_order() -> None:
    shuffled = [RETRIEVED[1], RETRIEVED[0]]
    assert reciprocal_rank(EXPECTED, shuffled, 5) == 0.5
    assert recall_at_k(EXPECTED, shuffled, 1) == 0.0


def test_empty_retrieval() -> None:
    assert recall_at_k(EXPECTED, [], 5) == 0.0
    assert precision_at_k(EXPECTED, [], 5) == 0.0
    assert reciprocal_rank(EXPECTED, [], 5) == 0.0
    assert hit_at_k(EXPECTED, [], 5) == 0.0


def test_duplicate_hits_are_not_double_counted_in_recall() -> None:
    two_chunks_one_location = [got(A, 10, 12, 1), got(A, 13, 15, 2)]
    assert recall_at_k([exp(A, 10, 20), exp(B, 1, 2)], two_chunks_one_location, 5) == 0.5
    # precision counts chunks: both chunks match
    assert precision_at_k([exp(A, 10, 20)], two_chunks_one_location, 5) == 1.0
    # one chunk overlapping two expected locations covers both
    assert recall_at_k([exp(A, 10, 12), exp(A, 14, 16)], [got(A, 10, 20, 1)], 1) == 1.0


def test_hit_at_k() -> None:
    assert hit_at_k(EXPECTED, RETRIEVED, 1) == 0.0
    assert hit_at_k(EXPECTED, RETRIEVED, 2) == 1.0


def test_metrics_validate_inputs() -> None:
    with pytest.raises(ValueError, match="k must be"):
        recall_at_k(EXPECTED, RETRIEVED, 0)
    with pytest.raises(ValueError, match="at least one"):
        recall_at_k([], RETRIEVED, 1)


# --- false positives -------------------------------------------------------------------------


def test_false_positive_with_threshold() -> None:
    results = [got(A, 1, 2, 1, 0.6), got(A, 3, 4, 2, 0.2)]
    assert is_false_positive(results, tau_rel=0.5)
    assert is_false_positive(results, tau_rel=0.6)  # boundary is inclusive
    assert not is_false_positive(results, tau_rel=0.7)
    assert not is_false_positive([], tau_rel=0.0)


def test_false_positive_without_threshold_counts_any_result() -> None:
    assert is_false_positive([got(A, 1, 2, 1, 0.01)], tau_rel=None)
    assert not is_false_positive([], tau_rel=None)


def test_tau_rel_is_required_and_validated() -> None:
    with pytest.raises(TypeError):
        is_false_positive([])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="tau_rel"):
        is_false_positive([], tau_rel=1.5)


# --- aggregation -----------------------------------------------------------------------------


def q(
    qid: str, kind: str, expected: tuple[ExpectedLocation, ...] = (), cat: str | None = None
) -> EvalQuery:
    return EvalQuery(query_id=qid, kind=kind, expected=expected, category=cat)


QUERIES = [
    q("r1", "relevant", (exp(A, 1, 10),), "unit_test"),
    q("r2", "relevant", (exp(A, 1, 10), exp(B, 1, 10)), "unit_test"),
    q("d1", "duplicate_symbol", (exp(A, 1, 10),), None),
    q("n1", "irrelevant", (), None),
    q("n2", "insufficient_evidence", (), "docker_build"),
    q("n3", "irrelevant", (), None),
]
RESULTS = {
    "r1": [got(A, 1, 5, 1)],  # recall 1, precision 1, rr 1
    "r2": [got(B, 50, 60, 1), got(A, 1, 5, 2)],  # recall .5, precision .5, rr .5
    "d1": [],  # all zero
    "n1": [got(A, 1, 5, 1, 0.8)],  # false positive at tau 0.5
    "n2": [got(A, 1, 5, 1, 0.3)],  # not a false positive at tau 0.5
}  # n3 has no results provided


def test_evaluate_aggregates_and_breakdowns() -> None:
    rep = evaluate(QUERIES, RESULTS, k=5, tau_rel=0.5)
    assert rep.overall.means["recall_at_k"] == pytest.approx(0.5)
    assert rep.overall.means["precision_at_k"] == pytest.approx(0.5)
    assert rep.overall.means["mrr"] == pytest.approx(0.5)
    assert rep.overall.false_positive_rate == pytest.approx(0.5)
    assert (rep.overall.n_positive, rep.overall.n_negative) == (3, 2)
    assert rep.missing_query_ids == ("n3",)
    assert (rep.n_queries, rep.n_evaluated) == (6, 5)
    assert set(rep.by_kind) == {
        "relevant",
        "duplicate_symbol",
        "irrelevant",
        "insufficient_evidence",
    }
    assert rep.by_kind["relevant"].means["recall_at_k"] == pytest.approx(0.75)
    assert rep.by_kind["duplicate_symbol"].means["mrr"] == 0.0
    assert rep.by_kind["relevant"].false_positive_rate is None
    assert rep.by_kind["irrelevant"].false_positive_rate == 1.0
    assert rep.by_kind["irrelevant"].means["mrr"] is None
    assert rep.by_category["unit_test"].means["mrr"] == pytest.approx(0.75)
    assert rep.by_category["docker_build"].false_positive_rate == 0.0
    assert set(rep.by_category) == {"unit_test", "docker_build", "uncategorized"}


def test_evaluate_without_threshold_and_extra_metric() -> None:
    rep = evaluate(QUERIES, RESULTS, k=5, tau_rel=None, metrics=("hit_at_k",))
    assert rep.overall.false_positive_rate == 1.0  # n1 and n2 both returned something
    assert rep.overall.means == {"hit_at_k": pytest.approx(2 / 3)}


def test_evaluate_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="unknown metrics"):
        evaluate(QUERIES, RESULTS, k=5, tau_rel=0.5, metrics=("nope",))
    with pytest.raises(ValueError, match="k must be"):
        evaluate(QUERIES, RESULTS, k=0, tau_rel=0.5)
    with pytest.raises(ValueError, match="duplicate query_id"):
        evaluate([QUERIES[0], QUERIES[0]], RESULTS, k=5, tau_rel=0.5)


def test_evaluate_empty_input_gives_none_means() -> None:
    rep = evaluate([], {}, k=3, tau_rel=0.5)
    assert rep.overall.means["mrr"] is None
    assert rep.overall.false_positive_rate is None


def test_json_round_trip_with_config() -> None:
    rep = evaluate(QUERIES, RESULTS, k=5, tau_rel=0.5)
    config = {
        "tau_conf": 0.7,
        "embedding_model": "fake-embedder",
        "chunking": {"max_lines": 80, "overlap": 5},
    }
    text = rep.to_json(config)
    data = json.loads(text)
    assert data == rep.to_json_dict(config)
    assert data["config"] == {**config, "k": 5, "tau_rel": 0.5}
    assert data["overall"]["means"]["mrr"] == pytest.approx(0.5)
    assert data["missing_query_ids"] == ["n3"]
    assert text == rep.to_json(dict(reversed(list(config.items()))))  # stable key order
    assert list(data) == sorted(data)


def test_json_config_validation() -> None:
    rep = evaluate(QUERIES, RESULTS, k=5, tau_rel=0.5)
    with pytest.raises(ValueError, match="missing required keys"):
        rep.to_json_dict({"tau_conf": 0.7})
    full: dict[str, Any] = {"tau_conf": 0.7, "embedding_model": "m", "chunking": {}, "k": 9}
    with pytest.raises(ValueError, match="conflicts"):
        rep.to_json_dict(full)


# --- contract conversion ---------------------------------------------------------------------


def make_result(rank: int, path: str, start: int, end: int, relevance: float) -> RetrievalResult:
    return RetrievalResult(
        result_id=f"chunk-{rank}",
        source_type=SourceType.CODE,
        content="code",
        evidence_ref=CodeRef(
            repository="acme/orders",
            commit_sha="a" * 40,
            path=path,
            start_line=start,
            end_line=end,
        ),
        relevance=relevance,
        rank=rank,
        metadata=CodeResultMetadata(
            chunk_id=f"chunk-{rank}",
            repository="acme/orders",
            commit_sha="a" * 40,
            path=path,
            chunk_kind="method",
            start_line=start,
            end_line=end,
            is_test=False,
        ),
    )


def make_response(
    status: RetrievalStatus, results: tuple[RetrievalResult, ...]
) -> RetrievalResponse:
    return RetrievalResponse(
        status=status,
        results=results,
        query_echo=RetrievalQuery(text="q", top_k=5),
        embedding_model="fake",
        index_version="v1",
        thresholds_applied=AppliedThresholds(top_k=5, tau_rel=0.3, tau_conf=0.6),
    )


@pytest.mark.parametrize("status", [RetrievalStatus.SUCCESS, RetrievalStatus.LOW_CONFIDENCE])
def test_retrieved_from_response_with_results(status: RetrievalStatus) -> None:
    resp = make_response(status, (make_result(1, A, 3, 9, 0.8), make_result(2, B, 1, 4, 0.5)))
    assert retrieved_from_response(resp) == [got(A, 3, 9, 1, 0.8), got(B, 1, 4, 2, 0.5)]


def test_retrieved_from_response_no_relevant_results() -> None:
    assert retrieved_from_response(make_response(RetrievalStatus.NO_RELEVANT_RESULTS, ())) == []


# --- dataset ---------------------------------------------------------------------------------


def test_every_dataset_record_parses() -> None:
    lines = [ln for ln in QUERIES_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    parsed = [parse_query_record(json.loads(ln)) for ln in lines]
    assert len(parsed) == len(lines) > 0
    assert len({p.query_id for p in parsed}) == len(parsed)
    assert all(p.is_negative == (not p.expected) for p in parsed)


@pytest.mark.parametrize(
    "record",
    [
        {"kind": "relevant", "expected": [{"path": "a", "start_line": 1, "end_line": 2}]},
        {"query_id": "x", "kind": "weird", "expected": "none"},
        {"query_id": "x", "kind": "relevant", "expected": "none"},
        {"query_id": "x", "kind": "relevant", "expected": []},
        {"query_id": "x", "kind": "irrelevant", "expected": []},
        {
            "query_id": "x",
            "kind": "relevant",
            "expected": [{"path": "a", "start_line": 5, "end_line": 2}],
        },
        {
            "query_id": "x",
            "kind": "relevant",
            "expected": [{"path": "a", "start_line": "1", "end_line": 2}],
        },
        {"query_id": "x", "kind": "irrelevant", "expected": "none", "filters": 3},
    ],
)
def test_parse_query_record_rejects_malformed(record: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="malformed query record"):
        parse_query_record(record)


# --- properties ------------------------------------------------------------------------------

paths = st.sampled_from([A, B, "src/C.java"])


@st.composite
def ranges(draw: st.DrawFn) -> tuple[str, int, int]:
    start = draw(st.integers(1, 40))
    return draw(paths), start, start + draw(st.integers(0, 15))


expected_lists = st.lists(ranges(), min_size=1, max_size=4).map(
    lambda xs: [ExpectedLocation(*x) for x in xs]
)
retrieved_lists = st.lists(ranges(), max_size=8).map(
    lambda xs: [RetrievedLocation(*x, i, 0.5) for i, x in enumerate(xs, start=1)]
)


@given(expected_lists, retrieved_lists, st.integers(1, 10))
def test_property_metrics_in_unit_interval(
    expected: list[ExpectedLocation], retrieved: list[RetrievedLocation], k: int
) -> None:
    for fn in (recall_at_k, precision_at_k, reciprocal_rank, hit_at_k):
        assert 0.0 <= fn(expected, retrieved, k) <= 1.0


@given(expected_lists, retrieved_lists, st.integers(1, 9))
def test_property_recall_and_mrr_non_decreasing_in_k(
    expected: list[ExpectedLocation], retrieved: list[RetrievedLocation], k: int
) -> None:
    assert recall_at_k(expected, retrieved, k) <= recall_at_k(expected, retrieved, k + 1)
    assert reciprocal_rank(expected, retrieved, k) <= reciprocal_rank(expected, retrieved, k + 1)


@given(expected_lists, retrieved_lists, st.integers(1, 10))
def test_property_mrr_is_one_when_first_result_matches(
    expected: list[ExpectedLocation], retrieved: list[RetrievedLocation], k: int
) -> None:
    first = expected[0]
    top = RetrievedLocation(first.path, first.start_line, first.end_line, 0, 0.9)
    assert reciprocal_rank(expected, [top, *retrieved], k) == 1.0


@given(ranges(), ranges())
def test_property_match_is_symmetric(a: tuple[str, int, int], b: tuple[str, int, int]) -> None:
    assert locations_match(ExpectedLocation(*a), RetrievedLocation(*b, 1, 0.5)) == locations_match(
        ExpectedLocation(*b), RetrievedLocation(*a, 1, 0.5)
    )
