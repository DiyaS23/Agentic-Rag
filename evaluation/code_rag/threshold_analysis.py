"""Offline threshold analysis for the Code RAG (OD-11, task 10.5 follow-up). Developer A.

``run_eval`` measures one ``tau_rel`` per run. This module reads the per-query reports recorded
with ``--tau-rel none`` and derives everything else from them. Nothing is embedded or retrieved
again and no model is needed.

Why this is exact
    The harness sends ``top_k = k`` and ``min_relevance = tau_rel``. The retriever drops results
    below ``tau_rel`` first and cuts at ``top_k`` last, and the no-threshold report keeps the
    top ``k`` results in rank order. Keeping the results with ``relevance >= tau_rel`` from that
    list therefore gives the same results as a run at ``tau_rel``. Use ``--verify`` to check this
    against a recorded run at a threshold. Metrics come from ``evaluation.code_rag.metrics`` so the
    definitions are the harness's own.

What is computed (nothing is chosen or applied)
    * For every ``tau_rel`` on a fine grid: Recall@k, Precision@k and MRR over positive queries,
      the false-positive rate on all, ``irrelevant`` and ``insufficient_evidence`` negatives, and
      the margin ``tau_rel - highest negative top-1 relevance``.
    * For every ``tau_conf`` candidate: how many queries have a top-1 relevance at or above it,
      the share of those whose top-1 chunk matches an expected location (top-1 precision), and the
      share of positive queries that would be confident.
    * Stability of the zero-false-positive ``tau_rel``: leave-one-out over the negatives and a
      deterministic k-fold over negatives and positives. The ``tau_rel`` is re-derived without the
      held-out queries (lowest grid value above every remaining negative top-1) and then applied to
      the held-out ones.

``tau_conf`` must be at least ``tau_rel`` (the retriever raises it otherwise), and the ``tau_conf``
tables assume that. Usage::

    python -m evaluation.code_rag.threshold_analysis --report <taunone.json> [--report ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from evaluation.code_rag.metrics import (
    EvalQuery,
    RetrievedLocation,
    evaluate,
    locations_match,
)
from evaluation.code_rag.run_eval import REPO_ROOT, load_queries

ANALYSIS_VERSION: Final = "1"
DEFAULT_OUT_DIR: Final = Path("evaluation") / "results" / "code_rag"
GRID_START: Final = 30
GRID_STOP: Final = 90
"""``tau_rel`` grid in hundredths: 0.30 to 0.90 inclusive, step 0.01."""
DEFAULT_TAU_CONF: Final[tuple[float, ...]] = tuple(
    i / 100 for i in range(GRID_START, GRID_STOP + 1)
)
"""``tau_conf`` candidates, 0.30 to 0.90 step 0.01. Not a proposal."""
WILSON_Z: Final = 1.959964
"""Two-sided 95% normal quantile for the Wilson score interval."""
DEFAULT_FOLDS: Final = 5
DIGITS: Final = 6
VERIFY_TOLERANCE: Final = 1e-6
"""Recorded reports round to 9 digits. Anything beyond this tolerance is a real difference."""


class AnalysisError(ValueError):
    """A report or query file is unusable. The message names the problem, not file content."""


# --- inputs ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryRun:
    """One query with its recorded no-threshold results (top ``k``, rank order)."""

    query: EvalQuery
    retrieved: tuple[RetrievedLocation, ...]

    @property
    def top1(self) -> float | None:
        """Relevance of the best result, or ``None`` when nothing was returned."""
        return self.retrieved[0].relevance if self.retrieved else None

    @property
    def top1_correct(self) -> bool:
        """True when the best result matches an expected location."""
        return bool(self.retrieved) and any(
            locations_match(e, self.retrieved[0]) for e in self.query.expected
        )


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        msg = f"cannot read report {path.name}"
        raise AnalysisError(msg) from None
    if not isinstance(data, dict):
        msg = f"report {path.name} is not a JSON object"
        raise AnalysisError(msg)
    return data


def runs_from_report(
    report: Mapping[str, Any], queries: Sequence[EvalQuery], *, k: int | None = None
) -> list[QueryRun]:
    """Join the per-query results of a no-threshold report with the parsed queries.

    Raises:
        AnalysisError: When the report has a threshold, when query IDs or kinds differ from
            ``queries``, when a query errored, or when results are not in descending relevance
            order.
    """
    config = report.get("config", {})
    if config.get("tau_rel") is not None:
        msg = "report was run with a tau_rel; the analysis needs a no-threshold report"
        raise AnalysisError(msg)
    cutoff = k if k is not None else int(config.get("k", 0))
    by_id = {q.query_id: q for q in queries}
    entries = report.get("per_query", [])
    if {e["query_id"] for e in entries} != set(by_id) or len(entries) != len(by_id):
        msg = "report and queries file do not contain the same query IDs"
        raise AnalysisError(msg)
    runs: list[QueryRun] = []
    for entry in sorted(entries, key=lambda e: str(e["query_id"])):
        query = by_id[entry["query_id"]]
        if entry.get("error") is not None:
            msg = f"query {query.query_id} errored in the report"
            raise AnalysisError(msg)
        if entry["kind"] != query.kind:
            msg = f"query {query.query_id} has a different kind in the report"
            raise AnalysisError(msg)
        retrieved = tuple(
            RetrievedLocation(
                path=r["path"],
                start_line=int(r["start_line"]),
                end_line=int(r["end_line"]),
                rank=int(r["rank"]),
                relevance=float(r["relevance"]),
            )
            for r in sorted(entry["retrieved"], key=lambda r: int(r["rank"]))
        )
        scores = [r.relevance for r in retrieved]
        if scores != sorted(scores, reverse=True):
            msg = f"query {query.query_id}: results are not in descending relevance order"
            raise AnalysisError(msg)
        if cutoff and len(retrieved) > cutoff:
            msg = f"query {query.query_id}: more results than k={cutoff}"
            raise AnalysisError(msg)
        runs.append(QueryRun(query, retrieved))
    return runs


# --- core computations -----------------------------------------------------------------------


def tau_grid(start: int = GRID_START, stop: int = GRID_STOP) -> tuple[float, ...]:
    """Grid from ``start / 100`` to ``stop / 100`` inclusive in steps of 0.01, without drift."""
    return tuple(i / 100 for i in range(start, stop + 1))


def apply_tau(run: QueryRun, tau_rel: float, k: int) -> list[RetrievedLocation]:
    """Results a retriever returns at ``tau_rel``: drop ``relevance < tau_rel``, then cut at k."""
    return [r for r in run.retrieved if r.relevance >= tau_rel][:k]


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, DIGITS) + 0.0


def _negative_tops(runs: Sequence[QueryRun]) -> list[float]:
    return [t for r in runs if r.query.is_negative and (t := r.top1) is not None]


def quality_at(runs: Sequence[QueryRun], tau_rel: float, k: int) -> dict[str, Any]:
    """Harness metrics for ``runs`` at ``tau_rel``, computed with ``metrics.evaluate``."""
    queries = [r.query for r in runs]
    results = {r.query.query_id: apply_tau(r, tau_rel, k) for r in runs}
    report = evaluate(queries, results, k=k, tau_rel=tau_rel)
    means = report.overall.means
    fp_count: dict[str, int] = {}
    fp_rate: dict[str, float | None] = {"all": report.overall.false_positive_rate}
    for kind, group in report.by_kind.items():
        if group.false_positive_rate is not None:
            fp_rate[kind] = group.false_positive_rate
    for kind in ("all", *sorted(k_ for k_ in fp_rate if k_ != "all")):
        members = [
            r for r in runs if r.query.is_negative and (kind == "all" or r.query.kind == kind)
        ]
        fp_count[kind] = sum(1 for r in members if results[r.query.query_id])
    return {
        "recall_at_k": _round(means["recall_at_k"]),
        "precision_at_k": _round(means["precision_at_k"]),
        "mrr": _round(means["mrr"]),
        "fp_rate": {key: _round(value) for key, value in fp_rate.items()},
        "fp_count": fp_count,
        "queries_without_results": sum(1 for r in runs if not results[r.query.query_id]),
    }


def tau_rel_table(runs: Sequence[QueryRun], grid: Sequence[float], k: int) -> list[dict[str, Any]]:
    """One row per grid value: quality, false positives and the margin to the best negative."""
    negatives = _negative_tops(runs)
    highest = max(negatives) if negatives else None
    rows: list[dict[str, Any]] = []
    for tau in grid:
        row = {"tau_rel": tau, **quality_at(runs, tau, k)}
        row["margin_to_highest_negative"] = None if highest is None else _round(tau - highest)
        rows.append(row)
    return rows


def _correct_at_top1(runs: Sequence[QueryRun], tau_conf: float) -> tuple[int, int, int, int]:
    """(confident queries, correct among them, confident positives, confident negatives)."""
    confident = [r for r in runs if (t := r.top1) is not None and t >= tau_conf]
    correct = sum(1 for r in confident if r.top1_correct)
    positives = sum(1 for r in confident if not r.query.is_negative)
    return len(confident), correct, positives, len(confident) - positives


def wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion, or ``None`` when ``total`` is 0."""
    if total <= 0:
        return None
    z2 = WILSON_Z**2
    p = successes / total
    centre = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = WILSON_Z * math.sqrt(p * (1 - p) / total + z2 / (4 * total**2)) / (1 + z2 / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def tau_conf_table(runs: Sequence[QueryRun], candidates: Sequence[float]) -> list[dict[str, Any]]:
    """Top-1 precision among queries at or above each ``tau_conf``, and the confident share.

    ``top1_precision_all`` counts negatives as wrong (nothing they return is right).
    ``top1_precision_positive`` ignores negatives and comes with a 95% Wilson interval.
    ``positive_confident_share`` is taken over positive queries.
    """
    n_positive = sum(1 for r in runs if not r.query.is_negative)
    rows: list[dict[str, Any]] = []
    for tau in candidates:
        n, correct, pos, neg = _correct_at_top1(runs, tau)
        correct_pos = sum(
            1
            for r in runs
            if not r.query.is_negative and (t := r.top1) is not None and t >= tau and r.top1_correct
        )
        interval = wilson_interval(correct_pos, pos)
        rows.append(
            {
                "tau_conf": tau,
                "queries_at_or_above": n,
                "positive_at_or_above": pos,
                "negative_at_or_above": neg,
                "top1_correct": correct,
                "top1_precision_all": _round(correct / n) if n else None,
                "top1_precision_positive": _round(correct_pos / pos) if pos else None,
                "top1_precision_positive_wilson95": None
                if interval is None
                else [_round(interval[0]), _round(interval[1])],
                "positive_confident_share": _round(pos / n_positive) if n_positive else None,
            }
        )
    return rows


def zero_fp_tau(negative_tops: Sequence[float], grid: Sequence[float]) -> float | None:
    """Lowest grid value above every negative top-1 (``relevance >= tau`` is a false positive).

    With no negatives the lowest grid value is returned. ``None`` means even the top of the grid
    does not clear the highest negative.
    """
    if not negative_tops:
        return grid[0]
    highest = max(negative_tops)
    return next((tau for tau in grid if tau > highest), None)


def leave_one_out(runs: Sequence[QueryRun], grid: Sequence[float], k: int) -> dict[str, Any]:
    """Re-derive the zero-FP ``tau_rel`` without each negative, then test it on that negative.

    Two readings are kept. On the grid, the held-out negative leaks when its top-1 is at or above
    the grid ``tau_rel``. Exactly, the threshold without it only has to clear the highest remaining
    negative, so the held-out negative leaks when it scores above that value, by the recorded
    exceedance. The grid reading can hide a leak that falls inside one grid step.
    """
    negatives = sorted((r for r in runs if r.query.is_negative), key=lambda r: r.query.query_id)
    rows: list[dict[str, Any]] = []
    for held in negatives:
        others = [r for r in negatives if r is not held]
        tau = zero_fp_tau(_negative_tops(others), grid)
        top = held.top1
        false_positive = tau is not None and top is not None and top >= tau
        others_max = max(_negative_tops(others), default=None)
        exceeds = (
            top - others_max
            if top is not None and others_max is not None and top > others_max
            else 0.0
        )
        recall = quality_at(runs, tau, k)["recall_at_k"] if tau is not None else None
        rows.append(
            {
                "held_out": held.query.query_id,
                "kind": held.query.kind,
                "held_out_top1": _round(top),
                "tau_rel": tau,
                "held_out_false_positive": false_positive,
                "others_highest_top1": _round(others_max),
                "held_out_exceeds_others_by": _round(exceeds),
                "recall_at_k": recall,
            }
        )
    taus = [float(r["tau_rel"]) for r in rows if r["tau_rel"] is not None]
    failures = [r["held_out"] for r in rows if r["held_out_false_positive"]]
    exact = [r for r in rows if float(r["held_out_exceeds_others_by"]) > 0.0]
    return {
        "n_false_positive_exact": len(exact),
        "exact_false_positive_query_ids": [r["held_out"] for r in exact],
        "largest_exceedance": max(
            (float(r["held_out_exceeds_others_by"]) for r in rows), default=0.0
        ),
        "rows": rows,
        "n_held_out": len(rows),
        "n_false_positive": len(failures),
        "false_positive_rate": _round(len(failures) / len(rows)) if rows else None,
        "false_positive_query_ids": failures,
        "tau_rel_min": min(taus) if taus else None,
        "tau_rel_max": max(taus) if taus else None,
        "distinct_tau_rel": sorted(set(taus)),
        "full_data_tau_rel": zero_fp_tau(_negative_tops(runs), grid),
    }


def k_fold(runs: Sequence[QueryRun], grid: Sequence[float], k: int, folds: int) -> dict[str, Any]:
    """Deterministic k-fold: fold = position in sorted ``query_id`` order modulo ``folds``.

    Negatives and positives are assigned separately so every fold has both. ``tau_rel`` is the
    zero-FP value from the training negatives. Held-out negatives give false positives and held-out
    positives give recall, precision and MRR at that ``tau_rel``.
    """
    if folds < 2:
        msg = f"folds must be >= 2, got {folds}"
        raise ValueError(msg)
    fold_of: dict[str, int] = {}
    for group in (True, False):
        members = sorted((r for r in runs if r.query.is_negative is group), key=_qid)
        for index, run in enumerate(members):
            fold_of[run.query.query_id] = index % folds
    rows: list[dict[str, Any]] = []
    pooled_fp = pooled_neg = pooled_exact = 0
    held_metrics: dict[str, list[float]] = {"recall_at_k": [], "precision_at_k": [], "mrr": []}
    for fold in range(folds):
        train = [r for r in runs if fold_of[r.query.query_id] != fold]
        test = [r for r in runs if fold_of[r.query.query_id] == fold]
        tau = zero_fp_tau(_negative_tops(train), grid)
        test_neg = [r for r in test if r.query.is_negative]
        test_pos = [r for r in test if not r.query.is_negative]
        fp = 0 if tau is None else sum(1 for r in test_neg if r.top1 is not None and r.top1 >= tau)
        metrics = quality_at(test_pos, tau, k) if tau is not None and test_pos else None
        if metrics is not None:
            for name, values in held_metrics.items():
                values.extend([float(metrics[name])] * len(test_pos))
        train_max = max(_negative_tops(train), default=None)
        exact_fp = sum(
            1
            for r in test_neg
            if r.top1 is not None and train_max is not None and r.top1 > train_max
        )
        pooled_exact += exact_fp
        pooled_fp += fp
        pooled_neg += len(test_neg)
        rows.append(
            {
                "fold": fold,
                "tau_rel": tau,
                "held_out_negatives": len(test_neg),
                "held_out_false_positives": fp,
                "train_highest_negative_top1": _round(train_max),
                "held_out_false_positives_exact": exact_fp,
                "held_out_positives": len(test_pos),
                "held_out_recall_at_k": None if metrics is None else metrics["recall_at_k"],
                "held_out_precision_at_k": None if metrics is None else metrics["precision_at_k"],
                "held_out_mrr": None if metrics is None else metrics["mrr"],
            }
        )
    return {
        "folds": folds,
        "rows": rows,
        "pooled_held_out_false_positives": pooled_fp,
        "pooled_held_out_negatives": pooled_neg,
        "pooled_held_out_false_positives_exact": pooled_exact,
        "pooled_false_positive_rate": _round(pooled_fp / pooled_neg) if pooled_neg else None,
        "pooled_held_out_recall_at_k": _round(_mean(held_metrics["recall_at_k"])),
        "pooled_held_out_precision_at_k": _round(_mean(held_metrics["precision_at_k"])),
        "pooled_held_out_mrr": _round(_mean(held_metrics["mrr"])),
    }


def _qid(run: QueryRun) -> str:
    return run.query.query_id


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def _describe(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": len(values),
        "min": _round(min(values)),
        "median": _round(statistics.median(values)),
        "max": _round(max(values)),
    }


def top1_summary(runs: Sequence[QueryRun]) -> dict[str, Any]:
    """Min, median and max top-1 relevance per group, and the negatives closest to the top."""
    out: dict[str, Any] = {
        "negative": _describe(_negative_tops(runs)),
        "positive": _describe(
            [t for r in runs if not r.query.is_negative and (t := r.top1) is not None]
        ),
    }
    for kind in sorted({r.query.kind for r in runs}):
        out[kind] = _describe(
            [t for r in runs if r.query.kind == kind and (t := r.top1) is not None]
        )
    ranked = sorted(
        (
            (t, r.query.query_id, r.query.kind)
            for r in runs
            if r.query.is_negative and (t := r.top1) is not None
        ),
        reverse=True,
    )
    out["highest_negatives"] = [
        {"query_id": q, "kind": kind, "top1": _round(t)} for t, q, kind in ranked[:5]
    ]
    out["positive_top1_incorrect"] = sum(
        1 for r in runs if not r.query.is_negative and not r.top1_correct
    )
    return out


# --- verification against a recorded run ------------------------------------------------------


def verify_against(runs: Sequence[QueryRun], recorded: Mapping[str, Any], k: int) -> dict[str, Any]:
    """Compare recomputed aggregates with a recorded run at a threshold.

    Returns the recorded ``tau_rel``, the largest absolute difference over Recall@k, Precision@k,
    MRR and the false-positive rate, and whether it is within :data:`VERIFY_TOLERANCE`.
    """
    config = recorded.get("config", {})
    tau = config.get("tau_rel")
    if tau is None:
        msg = "verification report has no tau_rel"
        raise AnalysisError(msg)
    mine = quality_at(runs, float(tau), k)
    overall = recorded["aggregates"]["overall"]
    pairs = {
        "recall_at_k": (mine["recall_at_k"], overall["means"]["recall_at_k"]),
        "precision_at_k": (mine["precision_at_k"], overall["means"]["precision_at_k"]),
        "mrr": (mine["mrr"], overall["means"]["mrr"]),
        "false_positive_rate": (mine["fp_rate"]["all"], overall["false_positive_rate"]),
    }
    diffs = {
        name: abs(float(a) - float(b)) if a is not None and b is not None else None
        for name, (a, b) in pairs.items()
    }
    worst = max((d for d in diffs.values() if d is not None), default=0.0)
    return {
        "recorded_tau_rel": tau,
        "recorded_run_started_at": recorded.get("run_metadata", {}).get("started_at"),
        "max_abs_difference": _round(worst),
        "matches": worst <= VERIFY_TOLERANCE,
    }


# --- report ----------------------------------------------------------------------------------


def git_state(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Current HEAD and whether the tree has uncommitted changes. Both ``None`` without git."""

    def run(*args: str) -> str | None:
        try:
            # Read-only metadata: a fixed git command, no shell, no external input.
            done = subprocess.run(  # noqa: S603
                ["git", *args],  # noqa: S607
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--", "evaluation", "src")
    return {
        "head": head,
        "uncommitted_changes_in_evaluation_or_src": None if status is None else bool(status),
    }


def build_analysis(
    runs: Sequence[QueryRun],
    *,
    k: int,
    model: str,
    grid: Sequence[float] | None = None,
    tau_conf: Sequence[float] = DEFAULT_TAU_CONF,
    folds: int = DEFAULT_FOLDS,
) -> dict[str, Any]:
    """All tables for one model, as plain data. Deterministic for the same input."""
    taus = tuple(grid) if grid is not None else tau_grid()
    negatives = _negative_tops(runs)
    return {
        "model": model,
        "counts": {
            "queries": len(runs),
            "positive": sum(1 for r in runs if not r.query.is_negative),
            "negative": sum(1 for r in runs if r.query.is_negative),
            "negative_by_kind": {
                kind: sum(1 for r in runs if r.query.kind == kind)
                for kind in sorted({r.query.kind for r in runs if r.query.is_negative})
            },
        },
        "top1_relevance": top1_summary(runs),
        "highest_negative_top1": _round(max(negatives)) if negatives else None,
        "zero_fp_tau_rel_full_data": zero_fp_tau(negatives, taus),
        "tau_rel_table": tau_rel_table(runs, taus, k),
        "tau_conf_table": tau_conf_table(runs, tau_conf),
        "leave_one_out_negatives": leave_one_out(runs, taus, k),
        "k_fold": k_fold(runs, taus, k, folds),
    }


def resolve_queries_path(report: Mapping[str, Any], override: Path | None) -> Path:
    """The queries file named by the report (relative to the repository root) or ``override``."""
    if override is not None:
        return override
    recorded = report.get("dataset", {}).get("path")
    if not isinstance(recorded, str) or not recorded:
        msg = "report has no dataset.path; pass --queries"
        raise AnalysisError(msg)
    path = Path(recorded)
    return path if path.is_absolute() else REPO_ROOT / path


def model_slug(model: str) -> str:
    """File-name part of a model ID: the text after the last ``/``, with unsafe characters out."""
    name = model.rsplit("/", 1)[-1]
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in name)


def analyze_report(
    report_path: Path,
    *,
    queries_path: Path | None = None,
    verify_paths: Sequence[Path] = (),
    tau_conf: Sequence[float] = DEFAULT_TAU_CONF,
    folds: int = DEFAULT_FOLDS,
) -> dict[str, Any]:
    """Read one no-threshold report and return the full analysis document."""
    report = _read_json(report_path)
    config = report.get("config", {})
    model = str(config.get("embedding_model", ""))
    k = int(config.get("k", 0))
    if not model or k < 1:
        msg = "report config lacks embedding_model or k"
        raise AnalysisError(msg)
    qpath = resolve_queries_path(report, queries_path)
    recorded_sha = report.get("dataset", {}).get("sha256")
    actual_sha = sha256_file(qpath)
    if recorded_sha != actual_sha:
        msg = "queries file SHA-256 differs from the one recorded in the report"
        raise AnalysisError(msg)
    runs = runs_from_report(report, load_queries(qpath), k=k)
    analysis = build_analysis(runs, k=k, model=model, tau_conf=tau_conf, folds=folds)
    verifications = []
    for path in verify_paths:
        verification = verify_against(runs, _read_json(path), k)
        verification["file"] = path.as_posix()
        verification["sha256"] = sha256_file(path)
        verifications.append(verification)
    return {
        "analysis_version": ANALYSIS_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Measured only. No threshold is chosen or applied by this analysis (OD-11).",
        "inputs": {
            "report": {"file": report_path.as_posix(), "sha256": sha256_file(report_path)},
            "queries": {"file": qpath.as_posix(), "sha256": actual_sha},
            "verification_reports": verifications,
        },
        "config": {
            "embedding_model": model,
            "k": k,
            "chunking": config.get("chunking"),
            "index_version": config.get("index_version"),
            "tau_rel_grid": {"start": GRID_START / 100, "stop": GRID_STOP / 100, "step": 0.01},
            "tau_conf_candidates": list(tau_conf),
            "folds": folds,
            "recorded_run": {
                "git_commit": report.get("run_metadata", {}).get("git_commit"),
                "started_at": report.get("run_metadata", {}).get("started_at"),
                "source_tree_sha256": report.get("run_metadata", {})
                .get("dataset", {})
                .get("source_tree_sha256"),
                "note": "git_commit is the HEAD recorded by the run. The code that ran may have "
                "had uncommitted changes.",
            },
        },
        "analysis_code": {
            "threshold_analysis_sha256": sha256_file(Path(__file__)),
            "metrics_sha256": sha256_file(Path(__file__).with_name("metrics.py")),
            "git": git_state(),
        },
        "analysis": analysis,
    }


def _floats(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Offline Code RAG threshold analysis (OD-11).")
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--queries", type=Path, default=None, help="default: from the report")
    parser.add_argument("--verify", type=Path, action="append", default=[])
    parser.add_argument("--tau-conf", type=_floats, default=list(DEFAULT_TAU_CONF))
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    try:
        for report_path in args.report:
            verify = _matching(report_path, args.verify)
            document = analyze_report(
                report_path,
                queries_path=args.queries,
                verify_paths=verify,
                tau_conf=args.tau_conf,
                folds=args.folds,
            )
            model = document["config"]["embedding_model"]
            out = args.out_dir / f"threshold-analysis-{model_slug(model)}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _summary(document, out)
    except AnalysisError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    return 0


def _matching(report: Path, verify: Sequence[Path]) -> list[Path]:
    """Verification reports from the same run: same timestamp and model prefix."""
    stem = report.name.removesuffix("-taunone.json")
    return [p for p in verify if p.name.startswith(stem)]


def _summary(document: Mapping[str, Any], out: Path) -> None:
    data = document["analysis"]
    loo = data["leave_one_out_negatives"]
    fold = data["k_fold"]
    sys.stdout.write(
        f"{data['model']}: highest negative top-1 {data['highest_negative_top1']}, "
        f"zero-FP tau_rel {data['zero_fp_tau_rel_full_data']}\n"
        f"  leave-one-out: {loo['n_false_positive']}/{loo['n_held_out']} held-out false "
        f"positives, tau_rel {loo['tau_rel_min']} to {loo['tau_rel_max']}\n"
        f"  leave-one-out exact: {loo['n_false_positive_exact']}/{loo['n_held_out']} leak, "
        f"largest exceedance {loo['largest_exceedance']}\n"
        f"  {fold['folds']}-fold: {fold['pooled_held_out_false_positives']}/"
        f"{fold['pooled_held_out_negatives']} held-out false positives "
        f"(exact: {fold['pooled_held_out_false_positives_exact']}), recall "
        f"{fold['pooled_held_out_recall_at_k']}\n"
    )
    for v in document["inputs"]["verification_reports"]:
        sys.stdout.write(
            f"  verified against tau_rel {v['recorded_tau_rel']}: max difference "
            f"{v['max_abs_difference']}, matches {v['matches']}\n"
        )
    sys.stdout.write(f"  wrote {out}\n")


__all__ = [
    "AnalysisError",
    "QueryRun",
    "analyze_report",
    "apply_tau",
    "build_analysis",
    "k_fold",
    "leave_one_out",
    "main",
    "quality_at",
    "runs_from_report",
    "tau_conf_table",
    "tau_grid",
    "tau_rel_table",
    "top1_summary",
    "verify_against",
    "wilson_interval",
    "zero_fp_tau",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
