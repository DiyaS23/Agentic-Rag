"""Task 13.4: the Knowledge RAG retrieval evaluation harness (requirement FR-22).

What it does:

1. Ingests ``knowledge_base/`` into a **temporary** store with the chosen embedder.
2. Runs every query of ``datasets/dev_b/retrieval/queries.jsonl`` through the real
   ``KnowledgeRetriever``.
3. Reports document-level Recall@k, Precision@k and MRR, the leakage rate of expected-irrelevant
   documents, whether irrelevant, insufficient-evidence and empty queries return nothing, and the
   behavior on conflicting, duplicate, incomplete, deprecated and missing-metadata cases.
4. Sweeps the relevance threshold and proposes ``tau_rel`` and ``tau_conf`` for **approval**. The
   proposal is not applied anywhere (OD-11).
5. Writes JSON that records the embedding model, the chunking settings, top-k and the thresholds.

It runs locally at zero cost with no network access once the embedding model is cached, and it needs
no Code-Aware RAG code. Mark: ``eval`` (excluded from CI).

Usage::

    uv run python -m evaluation.knowledge_rag.run_eval --embedder real
    uv run python -m evaluation.knowledge_rag.run_eval --embedder fake      # plumbing check only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from buildsage.contracts.enums import FailureCategory, RetrievalStatus
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.retrieval import KnowledgeFilters, RetrievalQuery
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.ingest import ingest_directory
from buildsage.knowledge_rag.retriever import KnowledgeRetriever
from evaluation.knowledge_rag.metrics import (
    document_ranking,
    leaked,
    mean,
    precision_at_k,
    rate,
    recall_at_k,
    reciprocal_rank,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUERIES = ROOT / "datasets" / "dev_b" / "retrieval" / "queries.jsonl"
DEFAULT_SOURCE = ROOT / "knowledge_base"
DEFAULT_RESULTS = ROOT / "evaluation" / "results" / "knowledge_rag"
DEFAULT_SWEEP = (
    0.0,
    0.2,
    0.3,
    0.4,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.72,
    0.74,
    0.76,
    0.78,
    0.8,
    0.85,
)
EMPTY_TARGET = 0.9
"""Share of irrelevant, insufficient and empty queries that must return nothing at the proposed
threshold."""


class EvalQuery(BaseModel):
    """One evaluation query with its expectations."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    text: str
    kind: str
    category: str | None = None
    filters: dict[str, list[str]] | None = None
    expected_relevant: list[str] = []
    expected_irrelevant: list[str] = []
    expect_empty: bool = False
    notes: str = ""


@dataclass(frozen=True, slots=True)
class QueryResult:
    """The outcome of one query."""

    query_id: str
    kind: str
    status: str
    chunks_returned: int
    ranking: list[str]
    top_relevance: float | None
    recall: float | None
    precision: float | None
    reciprocal_rank: float | None
    leaked: bool
    empty_correct: bool | None


def load_queries(path: Path) -> list[EvalQuery]:
    """Read the JSONL query file."""
    queries = [
        EvalQuery.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [q.query_id for q in queries]
    if len(ids) != len(set(ids)):
        msg = "duplicate query_id in the query file"
        raise ValueError(msg)
    return queries


def _filters(query: EvalQuery) -> KnowledgeFilters | None:
    if not query.filters:
        return None
    return KnowledgeFilters(
        categories=tuple(FailureCategory(c) for c in query.filters.get("categories", [])),
        doc_types=tuple(query.filters.get("doc_types", [])),  # type: ignore[arg-type]
    )


def evaluate_queries(
    retriever: KnowledgeRetriever,
    queries: Sequence[EvalQuery],
    *,
    k: int,
    tau_rel: float | None,
) -> list[QueryResult]:
    """Run ``queries`` and score each one. ``k`` is a number of documents."""
    results: list[QueryResult] = []
    for query in queries:
        response = retriever.retrieve(
            RetrievalQuery(
                text=query.text,
                top_k=min(100, k * 6),
                min_relevance=tau_rel,
                filters=_filters(query),
            )
        )
        ranking = document_ranking(
            r.metadata.doc_id  # type: ignore[union-attr]
            for r in response.results
        )
        empty_correct: bool | None = None
        if query.expect_empty:
            empty_correct = response.status is RetrievalStatus.NO_RELEVANT_RESULTS
        results.append(
            QueryResult(
                query_id=query.query_id,
                kind=query.kind,
                status=response.status.value,
                chunks_returned=len(response.results),
                ranking=ranking[: max(k, 10)],
                top_relevance=response.results[0].relevance if response.results else None,
                recall=recall_at_k(ranking, query.expected_relevant, k),
                precision=precision_at_k(ranking, query.expected_relevant, k),
                reciprocal_rank=reciprocal_rank(ranking, query.expected_relevant),
                leaked=leaked(ranking, query.expected_irrelevant, k),
                empty_correct=empty_correct,
            )
        )
    return results


def summarize(results: Sequence[QueryResult], queries: Sequence[EvalQuery]) -> dict[str, Any]:
    """Aggregate the per-query outcomes."""
    by_id = {q.query_id: q for q in queries}
    with_irrelevant = [r for r in results if by_id[r.query_id].expected_irrelevant]
    expecting_empty = [r for r in results if r.empty_correct is not None]

    def kind(name: str) -> list[QueryResult]:
        return [r for r in results if r.kind == name]

    def full_recall(rs: Sequence[QueryResult]) -> float | None:
        return rate(r.recall == 1.0 for r in rs)

    per_kind: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[QueryResult]] = defaultdict(list)
    for r in results:
        grouped[r.kind].append(r)
    for name, rs in sorted(grouped.items()):
        per_kind[name] = {
            "queries": len(rs),
            "recall": mean(r.recall for r in rs),
            "precision": mean(r.precision for r in rs),
            "mrr": mean(r.reciprocal_rank for r in rs),
            "leakage_rate": rate(r.leaked for r in rs),
            "empty_correct": rate(r.empty_correct for r in rs if r.empty_correct is not None),
        }
    return {
        "queries": len(results),
        "recall_at_k": mean(r.recall for r in results),
        "precision_at_k": mean(r.precision for r in results),
        "mrr": mean(r.reciprocal_rank for r in results),
        "leakage_rate": rate(r.leaked for r in with_irrelevant),
        "empty_result_correctness": rate(bool(r.empty_correct) for r in expecting_empty),
        "conflicting_both_returned": full_recall(kind("conflicting")),
        "duplicate_both_returned": full_recall(kind("duplicate")),
        "incomplete_documents_found": full_recall(kind("incomplete")),
        "deprecated_excluded": rate(not r.leaked for r in kind("deprecated")),
        "missing_metadata_not_returned": rate(not r.leaked for r in kind("missing_metadata")),
        "errors": sum(1 for r in results if r.status == "error"),
        "per_kind": per_kind,
    }


def propose_thresholds(
    sweep: Sequence[dict[str, Any]],
    results_at_zero: Sequence[QueryResult],
    queries: Sequence[EvalQuery],
) -> dict[str, Any]:
    """Propose ``tau_rel`` and ``tau_conf`` from the sweep. A proposal for approval, never applied.

    ``tau_rel`` is chosen among the thresholds where at least ``EMPTY_TARGET`` of the irrelevant,
    insufficient and empty queries return nothing. Take those with the best recall, then those with
    the best empty-query correctness. Of that stable range, take the middle one, so the value sits
    away from both edges of the range. ``tau_conf`` is the lower quartile of the best relevance of
    the answerable queries whose first document is relevant, so a weaker top result is flagged as
    low confidence. It is never below ``tau_rel``.
    """
    candidates = [
        row
        for row in sweep
        if row["empty_result_correctness"] is not None
        and row["empty_result_correctness"] >= EMPTY_TARGET
        and row["recall_at_k"] is not None
    ]
    if not candidates:
        return {"status": "no threshold met the empty-result target", "target": EMPTY_TARGET}
    top_recall = max(round(r["recall_at_k"], 6) for r in candidates)
    tied = [r for r in candidates if round(r["recall_at_k"], 6) == top_recall]
    top_empty = max(r["empty_result_correctness"] for r in tied)
    stable = sorted(
        (r for r in tied if r["empty_result_correctness"] == top_empty), key=lambda r: r["tau_rel"]
    )
    best = stable[len(stable) // 2]  # the middle of the stable range, away from both edges
    by_id = {q.query_id: q for q in queries}
    tops = sorted(
        r.top_relevance
        for r in results_at_zero
        if r.top_relevance is not None
        and by_id[r.query_id].expected_relevant
        and r.ranking
        and r.ranking[0] in by_id[r.query_id].expected_relevant
    )
    tau_conf = tops[len(tops) // 4] if tops else best["tau_rel"]
    return {
        "status": "pending approval (OD-11). Not applied anywhere.",
        "tau_rel": best["tau_rel"],
        "tau_conf": round(max(tau_conf, best["tau_rel"]), 4),
        "rule": (
            f"middle of the thresholds with the best recall@k and the best empty-query correctness, among "  # noqa: E501
            f"those where at least {EMPTY_TARGET:.0%} of irrelevant, insufficient and empty queries "  # noqa: E501
            "return nothing"
        ),
        "recall_at_k": best["recall_at_k"],
        "empty_result_correctness": best["empty_result_correctness"],
        "leakage_rate": best["leakage_rate"],
    }


def run_evaluation(
    *,
    embedder: Embedder,
    source: Path = DEFAULT_SOURCE,
    queries_path: Path = DEFAULT_QUERIES,
    k: int = 5,
    tau_rel: float | None = None,
    tau_conf: float | None = None,
    sweep: Sequence[float] = DEFAULT_SWEEP,
    config: KnowledgeRagConfig | None = None,
) -> dict[str, Any]:
    """Ingest into a temporary store, run the queries, and return the full result record."""
    config = config or KnowledgeRagConfig()
    queries = load_queries(queries_path)
    root = Path(tempfile.mkdtemp(prefix="knowledge-eval-"))
    index = KnowledgeIndex(root / "store", config)
    try:
        report = ingest_directory(source, index, embedder, config)
        retriever = KnowledgeRetriever(
            index,
            embedder,
            tau_rel=tau_rel,
            tau_conf=tau_conf,
            include_deprecated=config.include_deprecated,
        )
        main_results = evaluate_queries(retriever, queries, k=k, tau_rel=tau_rel)
        sweep_rows: list[dict[str, Any]] = []
        zero_results: list[QueryResult] = []
        for tau in sweep:
            rows = evaluate_queries(retriever, queries, k=k, tau_rel=tau)
            summary = summarize(rows, queries)
            sweep_rows.append(
                {
                    "tau_rel": tau,
                    "recall_at_k": summary["recall_at_k"],
                    "precision_at_k": summary["precision_at_k"],
                    "mrr": summary["mrr"],
                    "leakage_rate": summary["leakage_rate"],
                    "empty_result_correctness": summary["empty_result_correctness"],
                }
            )
            if tau == 0.0:
                zero_results = rows
        summary = summarize(main_results, queries)
        proposal = propose_thresholds(sweep_rows, zero_results or main_results, queries)
    finally:
        index.close()
        shutil.rmtree(root, ignore_errors=True)
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": {
            "embedding_model": embedder.model_name,
            "embedding_dimension": embedder.dimension,
            "top_k_documents": k,
            "tau_rel": tau_rel,
            "tau_conf": tau_conf,
            "chunking": {"max_chunk_chars": config.max_chunk_chars},
            "include_deprecated": config.include_deprecated,
            "collection": config.collection_name,
            "index_version": config.index_version,
            "queries_file": str(queries_path.relative_to(ROOT))
            if queries_path.is_relative_to(ROOT)
            else str(queries_path),
        },
        "corpus": {
            "documents_found": report.documents_found,
            "accepted": len(report.accepted),
            "rejected": report.rejected_count,
            "chunks": report.index_chunk_count,
            "warnings": len(report.warnings),
        },
        "summary": summary,
        "threshold_sweep": sweep_rows,
        "threshold_proposal": proposal,
        "queries": [asdict(r) for r in main_results],
    }


def _build_embedder(kind: str, model: str | None) -> Embedder:
    if kind == "fake":
        from buildsage.contracts.testing.fake_embedder import FakeEmbedder

        return FakeEmbedder(dimension=64)
    from buildsage.common.settings import load_settings
    from buildsage.knowledge_rag.embedding import SentenceTransformerEmbedder

    settings = load_settings()
    return SentenceTransformerEmbedder(
        model or settings.knowledge_embedding_model, batch_size=settings.embed_batch_size
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Knowledge RAG retrieval evaluation")
    parser.add_argument("--embedder", choices=("real", "fake"), default="real")
    parser.add_argument("--model", default=None, help="Sentence Transformers model id")
    parser.add_argument("--k", type=int, default=5, help="top-k documents for the metrics")
    parser.add_argument("--tau-rel", type=float, default=None)
    parser.add_argument("--tau-conf", type=float, default=None)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--out", type=Path, default=None, help="JSON file (default: results dir)")
    parser.add_argument(
        "--offline", action="store_true", help="forbid network access (HF_HUB_OFFLINE)"
    )
    args = parser.parse_args(argv)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    result = run_evaluation(
        embedder=_build_embedder(args.embedder, args.model),
        source=args.source,
        queries_path=args.queries,
        k=args.k,
        tau_rel=args.tau_rel,
        tau_conf=args.tau_conf,
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or DEFAULT_RESULTS / f"{stamp}-{args.embedder}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    sys.stdout.write(
        json.dumps({"written": str(out), "summary": result["summary"]}, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
