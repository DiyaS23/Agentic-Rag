"""Task 13.4: unit tests of the evaluation metrics and the harness plumbing.

The quality check against the real embedding model is marked ``eval`` and is excluded from CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evaluation.knowledge_rag import run_eval
from evaluation.knowledge_rag.metrics import (
    document_ranking,
    leaked,
    mean,
    precision_at_k,
    rate,
    recall_at_k,
    reciprocal_rank,
)

from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from tests.knowledge_rag.conftest import DATASET_DIR, KNOWLEDGE_BASE

QUERIES = DATASET_DIR / "retrieval" / "queries.jsonl"


# --------------------------------------------------------------------------- metrics
def test_document_ranking_counts_each_document_once_at_its_best_position() -> None:
    assert document_ranking(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
    assert document_ranking([]) == []


def test_recall_at_k() -> None:
    ranking = ["d1", "x", "d2", "y"]
    assert recall_at_k(ranking, ["d1", "d2"], 4) == 1.0
    assert recall_at_k(ranking, ["d1", "d2"], 2) == 0.5
    assert recall_at_k(ranking, ["d1", "d2", "d3"], 4) == pytest.approx(2 / 3)
    assert recall_at_k([], ["d1"], 5) == 0.0
    assert recall_at_k(ranking, [], 5) is None


def test_precision_at_k_is_over_the_returned_top_k() -> None:
    ranking = ["d1", "x", "d2", "y"]
    assert precision_at_k(ranking, ["d1", "d2"], 4) == 0.5
    assert precision_at_k(ranking, ["d1", "d2"], 1) == 1.0
    assert precision_at_k(["d1"], ["d1", "d2"], 5) == 1.0  # one document returned, and it is right
    assert precision_at_k([], ["d1"], 5) == 0.0
    assert precision_at_k(ranking, [], 5) is None


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["x", "d1"], ["d1"]) == 0.5
    assert reciprocal_rank(["d1"], ["d1", "d2"]) == 1.0
    assert reciprocal_rank(["x", "y"], ["d1"]) == 0.0
    assert reciprocal_rank(["x"], []) is None


def test_leakage_looks_only_at_the_top_k() -> None:
    assert leaked(["a", "bad"], ["bad"], 2) is True
    assert leaked(["a", "b", "bad"], ["bad"], 2) is False
    assert leaked(["a"], [], 5) is False


def test_mean_and_rate_ignore_missing_values() -> None:
    assert mean([1.0, None, 3.0]) == 2.0
    assert mean([None]) is None
    assert rate([True, False, True, True]) == 0.75
    assert rate([]) is None


# --------------------------------------------------------------------------- queries file
def test_the_query_file_loads_and_has_unique_ids() -> None:
    queries = run_eval.load_queries(QUERIES)
    assert len(queries) >= 50
    assert len({q.query_id for q in queries}) == len(queries)


def test_duplicate_query_ids_are_rejected(tmp_path: Path) -> None:
    line = '{"query_id": "a", "text": "t", "kind": "relevant"}\n'
    path = tmp_path / "q.jsonl"
    path.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate query_id"):
        run_eval.load_queries(path)


# --------------------------------------------------------------------------- harness
@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return run_eval.run_evaluation(
        embedder=FakeEmbedder(dimension=64),
        sweep=(0.0, 0.5, 0.9),
        tau_rel=0.5,
        tau_conf=0.7,
    )


def test_the_harness_records_the_configuration(result: dict[str, object]) -> None:
    config = result["configuration"]
    assert isinstance(config, dict)
    assert config["embedding_model"] == "fake-embedder-v1"
    assert config["embedding_dimension"] == 64
    assert config["top_k_documents"] == 5
    assert config["tau_rel"] == 0.5
    assert config["tau_conf"] == 0.7
    assert config["chunking"] == {"max_chunk_chars": 1500}
    assert config["include_deprecated"] is False
    assert config["collection"] == "buildsage_knowledge"


def test_the_harness_reports_every_agreed_metric(result: dict[str, object]) -> None:
    summary = result["summary"]
    assert isinstance(summary, dict)
    for key in (
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "leakage_rate",
        "empty_result_correctness",
        "conflicting_both_returned",
        "duplicate_both_returned",
        "incomplete_documents_found",
        "deprecated_excluded",
        "missing_metadata_not_returned",
        "per_kind",
    ):
        assert key in summary, key
    assert summary["errors"] == 0
    assert {"relevant", "conflicting", "irrelevant", "insufficient"} <= set(summary["per_kind"])
    for key in ("recall_at_k", "precision_at_k", "mrr", "leakage_rate", "empty_result_correctness"):
        assert 0.0 <= summary[key] <= 1.0


def test_the_harness_ingests_into_a_temporary_store_and_reports_the_corpus(
    result: dict[str, object],
) -> None:
    corpus = result["corpus"]
    assert corpus == {
        "documents_found": 57,
        "accepted": 47,
        "rejected": 10,
        "chunks": 258,
        "warnings": 37,
    }
    assert not (KNOWLEDGE_BASE / "index_meta.json").exists()


def test_the_sweep_and_the_proposal_are_not_applied(result: dict[str, object]) -> None:
    sweep = result["threshold_sweep"]
    assert isinstance(sweep, list)
    assert [row["tau_rel"] for row in sweep] == [0.0, 0.5, 0.9]
    proposal = result["threshold_proposal"]
    assert isinstance(proposal, dict)
    assert "pending approval" in proposal.get("status", "") or "no threshold" in proposal["status"]
    config = result["configuration"]
    assert isinstance(config, dict)
    assert config["tau_rel"] == 0.5  # the run used the value it was given, not the proposal


def test_a_higher_threshold_never_returns_more(result: dict[str, object]) -> None:
    sweep = result["threshold_sweep"]
    assert isinstance(sweep, list)
    empties = [row["empty_result_correctness"] for row in sweep]
    assert empties == sorted(empties)  # stricter threshold: more empty queries answered correctly


def test_every_query_is_scored_and_the_record_is_json(result: dict[str, object]) -> None:
    queries = result["queries"]
    assert isinstance(queries, list)
    assert len(queries) == len(run_eval.load_queries(QUERIES))
    json.dumps(result)
    assert all({"query_id", "kind", "status", "ranking"} <= set(q) for q in queries)


def test_the_proposal_rule_prefers_the_best_recall_that_meets_the_empty_target() -> None:
    queries = run_eval.load_queries(QUERIES)
    sweep = [
        {"tau_rel": 0.5, "recall_at_k": 0.99, "empty_result_correctness": 0.5, "leakage_rate": 0.3},
        {
            "tau_rel": 0.7,
            "recall_at_k": 0.95,
            "empty_result_correctness": 0.95,
            "leakage_rate": 0.1,
        },
        {"tau_rel": 0.8, "recall_at_k": 0.95, "empty_result_correctness": 1.0, "leakage_rate": 0.0},
        {"tau_rel": 0.9, "recall_at_k": 0.5, "empty_result_correctness": 1.0, "leakage_rate": 0.0},
    ]
    proposal = run_eval.propose_thresholds(sweep, [], queries)
    assert proposal["tau_rel"] == 0.8  # same recall as 0.7, so the stricter one wins the tie
    assert proposal["tau_conf"] >= proposal["tau_rel"]
    assert "pending approval" in proposal["status"]
    none_met = run_eval.propose_thresholds(
        [
            {
                "tau_rel": 0.5,
                "recall_at_k": 1.0,
                "empty_result_correctness": 0.1,
                "leakage_rate": 0.9,
            }
        ],
        [],
        queries,
    )
    assert "no threshold met" in none_met["status"]


def test_the_harness_needs_no_code_aware_rag() -> None:
    source = Path(run_eval.__file__).read_text(encoding="utf-8")
    for forbidden in ("code_rag", "pipeline", "agents.log_analysis", "agents.code_investigation"):
        assert forbidden not in source


# --------------------------------------------------------------------------- real model (eval)
@pytest.mark.eval
def test_real_model_quality_on_the_knowledge_dataset() -> None:
    """Needs the cached ``BAAI/bge-small-en-v1.5``. Run: ``pytest -m eval``."""
    pytest.importorskip("sentence_transformers")
    from buildsage.common.errors import EmbeddingUnavailableError
    from buildsage.knowledge_rag.embedding import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    try:
        embedder.embed_batch(["probe"])
    except EmbeddingUnavailableError:
        pytest.skip("the embedding model is not available offline")
    outcome = run_eval.run_evaluation(embedder=embedder, tau_rel=0.75, tau_conf=0.85)
    summary = outcome["summary"]
    assert summary["recall_at_k"] >= 0.9
    assert summary["mrr"] >= 0.85
    assert summary["empty_result_correctness"] >= 0.9
    assert summary["leakage_rate"] <= 0.1
    assert summary["conflicting_both_returned"] == 1.0
    assert summary["deprecated_excluded"] == 1.0
    assert summary["errors"] == 0
