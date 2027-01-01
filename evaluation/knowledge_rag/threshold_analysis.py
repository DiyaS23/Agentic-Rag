"""Threshold revalidation for the Knowledge RAG (OD-11), on any query set.

``run_eval`` reports metrics at one threshold. This module answers a different question: for a
fixed list of candidate ``(tau_rel, tau_conf)`` pairs, which queries become false negatives,
partial hits, false positives or "low confidence"? Nothing is tuned here. Each query is retrieved
once without a threshold, and every candidate pair is applied to those same scores, so the
comparison is exact.

Definitions, at document level with the top ``k`` documents kept at or above ``tau_rel``:

* **false negative**: an answerable query keeps none of its expected documents;
* **partial**: it keeps some but not all of them;
* **false positive**: a query that must return nothing keeps at least one document;
* **low confidence**: an answerable query keeps documents but its best score is below
  ``tau_conf``.

``separation`` reports the highest score of any must-be-empty query and the lowest best score of
an expected document over answerable queries. When the first is above the second, no single
``tau_rel`` separates the two groups.

Usage::

    python -m evaluation.knowledge_rag.threshold_analysis --offline \\
        --queries datasets/dev_b/retrieval/heldout_queries.jsonl --out results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from buildsage.contracts.retrieval import KnowledgeResultMetadata, RetrievalQuery
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.ingest import ingest_directory
from buildsage.knowledge_rag.retriever import KnowledgeRetriever
from evaluation.knowledge_rag.run_eval import (
    DEFAULT_SOURCE,
    EvalQuery,
    _build_embedder,
    _filters,
    load_queries,
)
from evaluation.knowledge_rag.run_recommendation_eval import git_commit

DEFAULT_PAIRS: Final[tuple[tuple[float, float], ...]] = (
    (0.70, 0.80),
    (0.72, 0.80),
    (0.74, 0.82),
    (0.76, 0.82),
    (0.76, 0.87),
    (0.78, 0.87),
    (0.80, 0.87),
)
"""Candidates around the provisional proposal (0.76, 0.87). Fixed in advance, not searched."""


@dataclass(frozen=True, slots=True)
class QueryScores:
    """The best relevance of every returned document for one query, without a threshold."""

    query_id: str
    kind: str
    expect_empty: bool
    expected: tuple[str, ...]
    best: dict[str, float] = field(default_factory=dict)

    @property
    def top(self) -> float:
        """The highest score of any document, or 0.0 when nothing was returned."""
        return max(self.best.values(), default=0.0)

    @property
    def best_expected(self) -> float:
        """The highest score of an expected document, or 0.0."""
        return max((self.best.get(d, 0.0) for d in self.expected), default=0.0)


@dataclass(frozen=True, slots=True)
class ThresholdOutcome:
    """What one ``(tau_rel, tau_conf)`` pair does to a query set."""

    tau_rel: float
    tau_conf: float
    answerable: int
    must_be_empty: int
    false_negatives: tuple[str, ...]
    partial: tuple[str, ...]
    false_positives: tuple[str, ...]
    low_confidence: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Separation:
    """How far apart the must-be-empty and the answerable queries score."""

    must_be_empty_max: float | None
    answerable_min: float | None
    answerable_median: float | None

    @property
    def separable(self) -> bool | None:
        """Whether some ``tau_rel`` puts every answerable query above every negative one."""
        if self.must_be_empty_max is None or self.answerable_min is None:
            return None
        return self.answerable_min > self.must_be_empty_max


def _answerable(rows: Sequence[QueryScores]) -> list[QueryScores]:
    return [r for r in rows if r.expected and not r.expect_empty]


def evaluate(
    rows: Sequence[QueryScores], tau_rel: float, tau_conf: float, *, k: int = 5
) -> ThresholdOutcome:
    """Apply one threshold pair to pre-computed scores."""
    fn: list[str] = []
    partial: list[str] = []
    fp: list[str] = []
    low: list[str] = []
    for row in rows:
        ranked = sorted(row.best.items(), key=lambda kv: (-kv[1], kv[0]))
        kept = [doc for doc, score in ranked if score >= tau_rel][:k]
        if row.expect_empty:
            if kept:
                fp.append(row.query_id)
            continue
        if not row.expected:
            continue
        found = set(kept) & set(row.expected)
        if not found:
            fn.append(row.query_id)
        elif found != set(row.expected):
            partial.append(row.query_id)
        if kept and row.top < max(tau_conf, tau_rel):
            low.append(row.query_id)
    return ThresholdOutcome(
        tau_rel=tau_rel,
        tau_conf=tau_conf,
        answerable=len(_answerable(rows)),
        must_be_empty=sum(1 for r in rows if r.expect_empty),
        false_negatives=tuple(fn),
        partial=tuple(partial),
        false_positives=tuple(fp),
        low_confidence=tuple(low),
    )


def separation(rows: Sequence[QueryScores]) -> Separation:
    """Score gap between must-be-empty queries and the expected documents of answerable ones."""
    negatives = [r.top for r in rows if r.expect_empty]
    positives = sorted(r.best_expected for r in _answerable(rows))
    return Separation(
        must_be_empty_max=max(negatives) if negatives else None,
        answerable_min=positives[0] if positives else None,
        answerable_median=positives[len(positives) // 2] if positives else None,
    )


def score_queries(retriever: KnowledgeRetriever, queries: Sequence[EvalQuery]) -> list[QueryScores]:
    """Retrieve every query once, without a threshold, and keep each document's best score."""
    rows: list[QueryScores] = []
    for query in queries:
        response = retriever.retrieve(
            RetrievalQuery(text=query.text, top_k=100, filters=_filters(query))
        )
        best: dict[str, float] = {}
        for result in response.results:
            meta = result.metadata
            if isinstance(meta, KnowledgeResultMetadata):
                best[meta.doc_id] = max(best.get(meta.doc_id, 0.0), result.relevance)
        rows.append(
            QueryScores(
                query_id=query.query_id,
                kind=query.kind,
                expect_empty=query.expect_empty,
                expected=tuple(query.expected_relevant),
                best=best,
            )
        )
    return rows


def build_report(
    rows_by_set: dict[str, list[QueryScores]],
    pairs: Sequence[tuple[float, float]],
    *,
    model: str,
    files: dict[str, Path],
) -> dict[str, Any]:
    """The JSON report: configuration, separation and the outcome of every pair per query set."""
    sets: dict[str, Any] = {}
    for name, rows in rows_by_set.items():
        sep = separation(rows)
        sets[name] = {
            "queries_file": files[name].as_posix(),
            "queries_sha256": file_sha256(files[name]),
            "separation": {**asdict(sep), "separable": sep.separable},
            "outcomes": [asdict(evaluate(rows, t, c)) for t, c in pairs],
            "per_query": [
                {
                    "query_id": r.query_id,
                    "kind": r.kind,
                    "expect_empty": r.expect_empty,
                    "top": round(r.top, 4),
                    "best_expected": round(r.best_expected, 4) if r.expected else None,
                }
                for r in rows
            ],
        }
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": {
            "embedding_model": model,
            "top_k_documents": 5,
            "pairs": [list(p) for p in pairs],
            "git_commit": git_commit(),
            "note": "Measured only. No threshold is chosen or applied by this analysis.",
        },
        "sets": sets,
    }


def file_sha256(path: Path) -> str:
    """SHA-256 of one query file, so a report names the exact queries it used."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Revalidate Knowledge RAG thresholds.")
    parser.add_argument("--queries", type=Path, action="append", required=True)
    parser.add_argument("--embedder", choices=("real", "fake"), default="real")
    parser.add_argument("--model", default=None)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="forbid network access")
    args = parser.parse_args(argv)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    embedder = _build_embedder(args.embedder, args.model)
    config = KnowledgeRagConfig()
    files = {path.stem: path for path in args.queries}
    # ChromaDB may keep its SQLite file open after close on Windows; a leftover temporary store
    # must not fail the run.
    with tempfile.TemporaryDirectory(
        prefix="knowledge-thresholds-", ignore_cleanup_errors=True
    ) as tmp:
        index = KnowledgeIndex(Path(tmp) / "store", config)
        try:
            ingest_directory(args.source, index, embedder, config)
            retriever = KnowledgeRetriever(index, embedder)
            rows = {name: score_queries(retriever, load_queries(p)) for name, p in files.items()}
        finally:
            index.close()
    report = build_report(rows, DEFAULT_PAIRS, model=embedder.model_name, files=files)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, data in report["sets"].items():
        sep = data["separation"]
        sys.stdout.write(
            f"{name}: must-be-empty max {sep['must_be_empty_max']}, answerable min "
            f"{sep['answerable_min']}, separable {sep['separable']}\n"
        )
        for o in data["outcomes"]:
            sys.stdout.write(
                f"  tau_rel {o['tau_rel']:.2f} tau_conf {o['tau_conf']:.2f}: "
                f"FN {len(o['false_negatives'])}/{o['answerable']} "
                f"FP {len(o['false_positives'])}/{o['must_be_empty']} "
                f"low-confidence {len(o['low_confidence'])}\n"
            )
    return 0


__all__ = [
    "DEFAULT_PAIRS",
    "QueryScores",
    "Separation",
    "ThresholdOutcome",
    "build_report",
    "evaluate",
    "file_sha256",
    "score_queries",
    "separation",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
