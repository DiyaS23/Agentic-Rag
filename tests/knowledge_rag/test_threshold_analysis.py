"""Threshold revalidation analysis: the scoring rules (no model) and an offline end-to-end run."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.knowledge_rag.threshold_analysis import (
    DEFAULT_PAIRS,
    QueryScores,
    evaluate,
    main,
    separation,
)

ROWS = [
    QueryScores("pos-1", "relevant", False, ("A",), {"A": 0.90, "B": 0.80}),
    QueryScores("pos-2", "relevant", False, ("A", "C"), {"A": 0.78, "C": 0.70}),
    QueryScores("pos-3", "relevant", False, ("D",), {"D": 0.72}),
    QueryScores("neg-1", "insufficient", True, (), {"X": 0.74}),
    QueryScores("neg-2", "irrelevant", True, (), {"Y": 0.50}),
    QueryScores("neg-3", "empty", True, (), {}),
]


def test_false_negatives_partials_and_false_positives_at_one_pair() -> None:
    out = evaluate(ROWS, 0.75, 0.85)
    assert out.answerable == 3
    assert out.must_be_empty == 3
    assert out.false_negatives == ("pos-3",)  # 0.72 is below 0.75
    assert out.partial == ("pos-2",)  # C (0.70) is dropped, A (0.78) is kept
    assert out.false_positives == ()  # neg-1 at 0.74 is below 0.75
    assert out.low_confidence == ("pos-2",)  # kept, but its best is below 0.85


def test_a_lower_threshold_trades_false_negatives_for_false_positives() -> None:
    out = evaluate(ROWS, 0.70, 0.80)
    assert out.false_negatives == ()
    assert out.partial == ()
    assert out.false_positives == ("neg-1",)


def test_a_tau_conf_at_or_below_tau_rel_flags_nothing() -> None:
    # A query that keeps documents has a top score of at least tau_rel.
    assert evaluate(ROWS, 0.75, 0.10).low_confidence == ()
    assert evaluate(ROWS, 0.75, 0.75).low_confidence == ()


def test_only_the_top_k_documents_count() -> None:
    row = QueryScores(
        "q", "relevant", False, ("Z",), {f"D{i}": 0.9 for i in range(5)} | {"Z": 0.85}
    )
    assert evaluate([row], 0.5, 0.5, k=5).false_negatives == ("q",)
    assert evaluate([row], 0.5, 0.5, k=6).false_negatives == ()


def test_separation_detects_overlapping_groups() -> None:
    sep = separation(ROWS)
    assert sep.must_be_empty_max == 0.74
    assert sep.answerable_min == 0.72
    assert sep.separable is False
    clean = separation([ROWS[0], ROWS[4]])
    assert clean.separable is True
    assert separation([]).separable is None


def test_the_candidate_pairs_include_the_current_proposal() -> None:
    assert (0.76, 0.87) in DEFAULT_PAIRS


def test_an_offline_run_writes_a_reproducible_report(tmp_path: Path) -> None:
    out = tmp_path / "analysis.json"
    queries = Path("datasets/dev_b/retrieval/heldout_queries.jsonl")
    assert main(["--embedder", "fake", "--queries", str(queries), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["configuration"]["embedding_model"] == "fake-embedder-v1"
    assert "No threshold is chosen" in report["configuration"]["note"]
    data = report["sets"]["heldout_queries"]
    assert len(data["per_query"]) == 29
    assert len(data["outcomes"]) == len(DEFAULT_PAIRS)
    assert len(data["queries_sha256"]) == 64
