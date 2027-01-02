"""Tests for the offline Code RAG threshold analysis (OD-11, task 10.5 follow-up).

Small synthetic queries with hand-computed expectations. Nothing here needs a model or an index.

Fixture (k = 5), expected locations in brackets:

    P1 relevant   [A 1-10]  results: A 1-10 @0.90, B 1-5 @0.80, C 1-5 @0.50
    P2 relevant   [B 1-5]   results: A 1-10 @0.85, B 1-5 @0.60
    N1 irrelevant           results: C 1-5 @0.55, A 20-30 @0.40
    N2 irrelevant           results: C 1-5 @0.65
    N3 insufficient         results: B 20-30 @0.45
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from evaluation.code_rag.metrics import EvalQuery, ExpectedLocation, RetrievedLocation
from evaluation.code_rag.run_eval import load_queries
from evaluation.code_rag.threshold_analysis import (
    AnalysisError,
    QueryRun,
    analyze_report,
    apply_tau,
    build_analysis,
    k_fold,
    leave_one_out,
    quality_at,
    runs_from_report,
    sha256_file,
    tau_conf_table,
    tau_grid,
    tau_rel_table,
    verify_against,
    wilson_interval,
    zero_fp_tau,
)

A = "src/A.java"
B = "src/B.java"
C = "src/C.java"
K = 5
GRID = tau_grid()


def _loc(path: str, start: int, end: int, rank: int, relevance: float) -> RetrievedLocation:
    return RetrievedLocation(path, start, end, rank, relevance)


def _run(
    query_id: str,
    kind: str,
    expected: tuple[ExpectedLocation, ...],
    results: list[tuple[str, int, int, float]],
) -> QueryRun:
    retrieved = tuple(_loc(p, s, e, i, r) for i, (p, s, e, r) in enumerate(results, start=1))
    return QueryRun(EvalQuery(query_id, kind, expected), retrieved)


def _fixture() -> list[QueryRun]:
    return [
        _run(
            "P1",
            "relevant",
            (ExpectedLocation(A, 1, 10),),
            [(A, 1, 10, 0.90), (B, 1, 5, 0.80), (C, 1, 5, 0.50)],
        ),
        _run(
            "P2",
            "relevant",
            (ExpectedLocation(B, 1, 5),),
            [(A, 1, 10, 0.85), (B, 1, 5, 0.60)],
        ),
        _run("N1", "irrelevant", (), [(C, 1, 5, 0.55), (A, 20, 30, 0.40)]),
        _run("N2", "irrelevant", (), [(C, 1, 5, 0.65)]),
        _run("N3", "insufficient_evidence", (), [(B, 20, 30, 0.45)]),
    ]


def test_grid_is_exact_hundredths() -> None:
    assert GRID[0] == 0.30
    assert GRID[-1] == 0.90
    assert len(GRID) == 61
    assert 0.70 in GRID
    assert 0.29 not in GRID


def test_apply_tau_filters_before_cutting_at_k() -> None:
    run = _fixture()[0]
    assert [r.relevance for r in apply_tau(run, 0.7, K)] == [0.90, 0.80]
    assert [r.relevance for r in apply_tau(run, 0.8, K)] == [0.90, 0.80]  # inclusive bound
    assert [r.relevance for r in apply_tau(run, 0.6, 1)] == [0.90]
    assert apply_tau(run, 0.95, K) == []


def test_quality_at_low_threshold() -> None:
    row = quality_at(_fixture(), 0.6, K)
    # P1 keeps A (hit) and B: recall 1, precision 1/2, MRR 1. P2 keeps A and B: recall 1,
    # precision 1/2, MRR 1/2.
    assert row["recall_at_k"] == 1.0
    assert row["precision_at_k"] == 0.5
    assert row["mrr"] == 0.75
    assert row["fp_rate"] == {"all": pytest.approx(1 / 3, abs=1e-6), "irrelevant": 0.5,
                              "insufficient_evidence": 0.0}  # fmt: skip
    assert row["fp_count"] == {"all": 1, "irrelevant": 1, "insufficient_evidence": 0}
    assert row["queries_without_results"] == 2  # N1 and N3 keep nothing at 0.6


def test_quality_at_high_threshold_loses_recall_and_false_positives() -> None:
    row = quality_at(_fixture(), 0.7, K)
    # P2 keeps only A 1-10 (no overlap with B 1-5): all three metrics are 0 for it.
    assert row["recall_at_k"] == 0.5
    assert row["precision_at_k"] == 0.25
    assert row["mrr"] == 0.5
    assert row["fp_rate"]["all"] == 0.0
    assert row["fp_count"]["all"] == 0
    assert row["queries_without_results"] == 3


def test_rel_table_margin_is_threshold_minus_highest_negative_top1() -> None:
    table = {row["tau_rel"]: row for row in tau_rel_table(_fixture(), [0.6, 0.65, 0.7], K)}
    assert table[0.6]["margin_to_highest_negative"] == pytest.approx(-0.05)
    assert table[0.65]["margin_to_highest_negative"] == 0.0
    assert table[0.65]["fp_count"]["all"] == 1  # relevance >= tau_rel counts
    assert table[0.7]["margin_to_highest_negative"] == pytest.approx(0.05)


def test_conf_table() -> None:
    rows = {r["tau_conf"]: r for r in tau_conf_table(_fixture(), [0.8, 0.88, 0.95])}
    at_08 = rows[0.8]
    assert at_08["queries_at_or_above"] == 2  # P1 0.90, P2 0.85
    assert at_08["top1_correct"] == 1  # P2's top-1 is A, which does not match B 1-5
    assert at_08["top1_precision_positive"] == 0.5
    assert at_08["positive_confident_share"] == 1.0
    assert at_08["negative_at_or_above"] == 0
    at_088 = rows[0.88]
    assert (at_088["queries_at_or_above"], at_088["top1_correct"]) == (1, 1)
    assert at_088["positive_confident_share"] == 0.5
    assert at_088["top1_precision_positive"] == 1.0
    empty = rows[0.95]
    assert empty["queries_at_or_above"] == 0
    assert empty["top1_precision_positive"] is None
    assert empty["top1_precision_positive_wilson95"] is None


def test_conf_table_counts_negatives_as_wrong() -> None:
    row = tau_conf_table(_fixture(), [0.5])[0]
    # P1, P2, N1 (0.55) and N2 (0.65) reach 0.5. Only P1's top-1 is right.
    assert row["queries_at_or_above"] == 4
    assert row["negative_at_or_above"] == 2
    assert row["top1_precision_all"] == 0.25
    assert row["top1_precision_positive"] == 0.5


def test_wilson_interval() -> None:
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(5, 10) or (0.0, 0.0)
    assert (round(low, 3), round(high, 3)) == (0.237, 0.763)
    low, high = wilson_interval(10, 10) or (0.0, 0.0)
    assert low == pytest.approx(0.722, abs=1e-3)
    assert high == pytest.approx(1.0)


def test_zero_fp_tau_is_lowest_grid_value_strictly_above_every_negative() -> None:
    assert zero_fp_tau([0.65, 0.55], GRID) == 0.66
    assert zero_fp_tau([0.699], GRID) == 0.70
    assert zero_fp_tau([0.70], GRID) == 0.71  # a score equal to tau_rel is a false positive
    assert zero_fp_tau([], GRID) == GRID[0]
    assert zero_fp_tau([0.95], GRID) is None


def test_leave_one_out_rederives_threshold_and_tests_the_held_out_negative() -> None:
    loo = leave_one_out(_fixture(), GRID, K)
    assert loo["full_data_tau_rel"] == 0.66
    rows = {r["held_out"]: r for r in loo["rows"]}
    # Without N2 (0.65) the highest remaining negative is N1 (0.55): tau_rel 0.56, and N2 leaks.
    assert rows["N2"]["tau_rel"] == 0.56
    assert rows["N2"]["held_out_false_positive"] is True
    assert rows["N2"]["held_out_exceeds_others_by"] == pytest.approx(0.10)
    assert rows["N1"]["tau_rel"] == 0.66
    assert rows["N1"]["held_out_false_positive"] is False
    assert rows["N1"]["held_out_exceeds_others_by"] == 0.0
    assert rows["N3"]["held_out_false_positive"] is False
    assert loo["n_held_out"] == 3
    assert loo["n_false_positive"] == 1
    assert loo["false_positive_query_ids"] == ["N2"]
    assert loo["n_false_positive_exact"] == 1
    assert loo["largest_exceedance"] == pytest.approx(0.10)
    assert (loo["tau_rel_min"], loo["tau_rel_max"]) == (0.56, 0.66)


def test_leave_one_out_grid_reading_can_hide_a_leak_inside_one_step() -> None:
    runs = [
        _run("N1", "irrelevant", (), [(C, 1, 5, 0.698)]),
        _run("N2", "irrelevant", (), [(C, 1, 5, 0.693)]),
        _run("P1", "relevant", (ExpectedLocation(A, 1, 10),), [(A, 1, 10, 0.9)]),
    ]
    loo = leave_one_out(runs, GRID, K)
    assert loo["n_false_positive"] == 0  # both negatives sit below 0.70
    assert loo["n_false_positive_exact"] == 1  # but N1 is 0.005 above the rest
    assert loo["largest_exceedance"] == pytest.approx(0.005)


def test_k_fold_is_deterministic_and_applies_the_training_threshold() -> None:
    result = k_fold(_fixture(), GRID, K, folds=3)
    assert k_fold(_fixture(), GRID, K, folds=3) == result
    # Negatives N1, N2, N3 and positives P1, P2 go to folds 0, 1, 2 and 0, 1 in sorted order.
    rows = result["rows"]
    assert [r["held_out_negatives"] for r in rows] == [1, 1, 1]
    assert [r["held_out_positives"] for r in rows] == [1, 1, 0]
    assert [r["tau_rel"] for r in rows] == [0.66, 0.56, 0.66]
    assert [r["held_out_false_positives"] for r in rows] == [0, 1, 0]
    assert [r["held_out_false_positives_exact"] for r in rows] == [0, 1, 0]
    assert rows[1]["train_highest_negative_top1"] == 0.55
    assert rows[2]["held_out_recall_at_k"] is None  # no held-out positive in fold 2
    assert result["pooled_held_out_false_positives"] == 1
    assert result["pooled_held_out_negatives"] == 3
    assert result["pooled_false_positive_rate"] == pytest.approx(1 / 3, abs=1e-6)
    # P1 at 0.66 keeps A and B: recall 1. P2 at 0.56 keeps A and B: recall 1.
    assert result["pooled_held_out_recall_at_k"] == 1.0


def test_k_fold_rejects_one_fold() -> None:
    with pytest.raises(ValueError, match="folds"):
        k_fold(_fixture(), GRID, K, folds=1)


def test_build_analysis_is_deterministic_and_reports_counts() -> None:
    first = build_analysis(_fixture(), k=K, model="m", folds=3)
    assert json.dumps(first, sort_keys=True) == json.dumps(
        build_analysis(_fixture(), k=K, model="m", folds=3), sort_keys=True
    )
    assert first["counts"] == {
        "queries": 5,
        "positive": 2,
        "negative": 3,
        "negative_by_kind": {"insufficient_evidence": 1, "irrelevant": 2},
    }
    assert first["highest_negative_top1"] == 0.65
    assert first["zero_fp_tau_rel_full_data"] == 0.66
    assert first["top1_relevance"]["negative"]["median"] == 0.55
    assert first["top1_relevance"]["highest_negatives"][0]["query_id"] == "N2"
    assert len(first["tau_rel_table"]) == 61


# --- reports ---------------------------------------------------------------------------------


def _write_inputs(tmp_path: Path, *, tau_rel: float | None = None) -> tuple[Path, Path]:
    queries = [
        {"query_id": "P1", "kind": "relevant", "text": "find a", "expected": [
            {"path": A, "start_line": 1, "end_line": 10}]},
        {"query_id": "N1", "kind": "irrelevant", "text": "weather", "expected": "none"},
    ]  # fmt: skip
    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text("\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8")

    def entry(qid: str, kind: str, results: list[tuple[str, int, int, float]]) -> dict[str, Any]:
        return {
            "query_id": qid,
            "kind": kind,
            "error": None,
            "retrieved": [
                {"path": p, "start_line": s, "end_line": e, "rank": i, "relevance": r}
                for i, (p, s, e, r) in enumerate(results, start=1)
            ],
        }

    report = {
        "config": {
            "embedding_model": "org/model-x",
            "k": K,
            "tau_rel": tau_rel,
            "chunking": {"max_chunk_lines": 80},
        },
        "dataset": {"path": "queries.jsonl", "sha256": sha256_file(queries_path)},
        "per_query": [
            entry("P1", "relevant", [(A, 1, 10, 0.9), (B, 1, 5, 0.4)]),
            entry("N1", "irrelevant", [(C, 1, 5, 0.5)]),
        ],
        "run_metadata": {"git_commit": "abc", "started_at": "2026-01-01T00:00:00Z"},
    }
    report_path = tmp_path / "20260101T000000Z-org_model-x-taunone.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return report_path, queries_path


def test_analyze_report_records_input_hashes_and_tables(tmp_path: Path) -> None:
    report_path, queries_path = _write_inputs(tmp_path)
    doc = analyze_report(report_path, queries_path=queries_path, folds=2)
    assert doc["inputs"]["report"]["sha256"] == sha256_file(report_path)
    assert doc["inputs"]["queries"]["sha256"] == sha256_file(queries_path)
    assert doc["config"]["embedding_model"] == "org/model-x"
    assert doc["config"]["k"] == K
    assert doc["config"]["recorded_run"]["git_commit"] == "abc"
    assert len(doc["analysis_code"]["threshold_analysis_sha256"]) == 64
    assert doc["analysis"]["zero_fp_tau_rel_full_data"] == 0.51
    assert "No threshold is chosen" in doc["note"]


def test_analyze_report_rejects_a_changed_queries_file(tmp_path: Path) -> None:
    report_path, queries_path = _write_inputs(tmp_path)
    queries_path.write_text(queries_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(AnalysisError, match="SHA-256"):
        analyze_report(report_path, queries_path=queries_path)


def test_analyze_report_rejects_a_thresholded_report(tmp_path: Path) -> None:
    report_path, queries_path = _write_inputs(tmp_path, tau_rel=0.7)
    with pytest.raises(AnalysisError, match="no-threshold"):
        analyze_report(report_path, queries_path=queries_path)


def test_runs_from_report_rejects_unsorted_results(tmp_path: Path) -> None:
    report_path, queries_path = _write_inputs(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["per_query"][0]["retrieved"][1]["relevance"] = 0.95
    with pytest.raises(AnalysisError, match="descending"):
        runs_from_report(report, load_queries(queries_path), k=K)


def test_verify_against_detects_match_and_mismatch(tmp_path: Path) -> None:
    report_path, queries_path = _write_inputs(tmp_path)
    runs = runs_from_report(
        json.loads(report_path.read_text(encoding="utf-8")), load_queries(queries_path), k=K
    )
    # At 0.6: P1 keeps A (recall 1, precision 1, MRR 1), N1 keeps nothing (FP rate 0).
    recorded: dict[str, Any] = {
        "config": {"tau_rel": 0.6},
        "aggregates": {
            "overall": {
                "means": {"recall_at_k": 1.0, "precision_at_k": 1.0, "mrr": 1.0},
                "false_positive_rate": 0.0,
            }
        },
    }
    assert verify_against(runs, recorded, K)["matches"] is True
    recorded["aggregates"]["overall"]["false_positive_rate"] = 1.0
    bad = verify_against(runs, recorded, K)
    assert bad["matches"] is False
    assert bad["max_abs_difference"] == 1.0


# --- recorded reports ------------------------------------------------------------------------

RESULTS = Path(__file__).parents[2] / "evaluation" / "results" / "code_rag"
RECORDED = [
    ("20261231T101232Z-BAAI_bge-small-en-v1.5", 0.70),
    ("20261231T101334Z-sentence-transformers_all-MiniLM-L6-v2", 0.37),
]


@pytest.mark.parametrize(("stem", "tau"), RECORDED)
def test_recorded_threshold_run_is_reproduced_from_the_no_threshold_report(
    stem: str, tau: float
) -> None:
    taunone = RESULTS / f"{stem}-taunone.json"
    at_tau = RESULTS / f"{stem}-tau{tau}.json"
    if not (taunone.exists() and at_tau.exists()):
        pytest.skip("recorded reports are not present")
    doc = analyze_report(taunone, verify_paths=[at_tau])
    (check,) = doc["inputs"]["verification_reports"]
    assert check["recorded_tau_rel"] == tau
    assert check["matches"] is True
