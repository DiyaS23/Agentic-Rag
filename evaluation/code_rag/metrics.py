"""Retrieval evaluation metrics for Code-Aware RAG (FR-21, task 10.4).

Everything here is pure, deterministic and uses the standard library plus the shared retrieval
contract. The indexing harness (``run_eval.py``) is not part of this module. It is blocked on task
10.1 (the real code retriever) and OD-2 (vector store and embedding model approval).

Matching rule (``datasets/dev_a/retrieval/README.md``)
    A retrieved chunk matches an expected location when both have the same POSIX path (exact string
    comparison) and their inclusive line ranges overlap: ``max(starts) <= min(ends)``. Touching
    ranges such as ``[1, 5]`` and ``[5, 9]`` overlap on line 5. ``[1, 4]`` and ``[5, 9]`` do not.

Duplicate matches
    * Recall counts expected locations. An expected location is covered once, however many
      retrieved chunks hit it (no double counting). One chunk that overlaps two expected locations
      covers both of them, because it really contains both.
    * Precision counts retrieved chunks. Every top-k chunk that matches at least one expected
      location counts once, even when several chunks hit the same expected location.
    * Reciprocal rank uses the first matching chunk only.

OD-11: ``tau_rel`` and ``tau_conf`` stay configurable. No function here has a default threshold.
The set of metrics is open: see :data:`AVAILABLE_METRICS` and :data:`DEFAULT_METRICS`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from buildsage.contracts.retrieval import CodeResultMetadata, RetrievalResponse

POSITIVE_KINDS: Final = frozenset({"relevant", "duplicate_symbol"})
"""Query kinds that have expected locations."""
NEGATIVE_KINDS: Final = frozenset({"irrelevant", "insufficient_evidence"})
"""Query kinds with ``expected == "none"``: nothing confident should be returned."""
ALL_KINDS: Final = POSITIVE_KINDS | NEGATIVE_KINDS
UNCATEGORIZED: Final = "uncategorized"
"""Breakdown key for queries whose ``category`` is ``null``."""


# --- locations -------------------------------------------------------------------------------


def _check_range(start_line: int, end_line: int) -> None:
    if start_line < 1 or end_line < start_line:
        msg = f"invalid line range [{start_line}, {end_line}]: need start >= 1 and end >= start"
        raise ValueError(msg)


@dataclass(frozen=True)
class ExpectedLocation:
    """An expected code location. Lines are 1-based and inclusive."""

    path: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class RetrievedLocation:
    """A retrieved chunk location with its 1-based rank and relevance score."""

    path: str
    start_line: int
    end_line: int
    rank: int
    relevance: float


def locations_match(expected: ExpectedLocation, retrieved: RetrievedLocation) -> bool:
    """Return True when the paths are equal and the inclusive line ranges overlap.

    Raises:
        ValueError: If either range has ``start < 1`` or ``end < start``.
    """
    _check_range(expected.start_line, expected.end_line)
    _check_range(retrieved.start_line, retrieved.end_line)
    if expected.path != retrieved.path:
        return False
    return max(expected.start_line, retrieved.start_line) <= min(
        expected.end_line, retrieved.end_line
    )


def retrieved_from_response(resp: RetrievalResponse) -> list[RetrievedLocation]:
    """Read the code locations of a response in rank order.

    Results whose metadata is not code metadata are ignored. A code response cannot contain
    them, so this is only a guard. A response without results (``no_relevant_results`` or
    ``error``) gives an empty list.
    """
    out = [
        RetrievedLocation(
            path=r.metadata.path,
            start_line=r.metadata.start_line,
            end_line=r.metadata.end_line,
            rank=r.rank,
            relevance=r.relevance,
        )
        for r in resp.results
        if isinstance(r.metadata, CodeResultMetadata)
    ]
    out.sort(key=lambda loc: loc.rank)
    return out


# --- queries ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalQuery:
    """One evaluation query. ``expected`` is empty exactly for the negative kinds."""

    query_id: str
    kind: str
    expected: tuple[ExpectedLocation, ...]
    category: str | None = None
    scenario_id: str | None = None
    filters: Mapping[str, Any] = field(default_factory=dict)
    text: str = ""
    """Text for ``RetrievalQuery.text``. Empty when absent. The metrics ignore it."""

    @property
    def is_negative(self) -> bool:
        """True for ``irrelevant`` and ``insufficient_evidence`` queries."""
        return self.kind in NEGATIVE_KINDS


def _require(cond: bool, query_id: object, why: str) -> None:
    if not cond:
        msg = f"malformed query record {query_id!r}: {why}"
        raise ValueError(msg)


def parse_query_record(record: Mapping[str, Any]) -> EvalQuery:
    """Convert one ``queries.jsonl`` record into an :class:`EvalQuery`.

    Raises:
        ValueError: With the query ID and the reason, when the record is malformed.
    """
    qid = record.get("query_id")
    _require(isinstance(qid, str) and bool(qid), qid, "query_id must be a non-empty string")
    kind = record.get("kind")
    _require(kind in ALL_KINDS, qid, f"unknown kind {kind!r}")
    assert isinstance(kind, str)  # noqa: S101 (narrowing for the type checker)
    raw = record.get("expected")
    expected: tuple[ExpectedLocation, ...]
    if kind in NEGATIVE_KINDS:
        _require(raw == "none", qid, f"kind {kind!r} needs expected 'none'")
        expected = ()
    else:
        _require(
            isinstance(raw, list) and len(raw) > 0,
            qid,
            f"kind {kind!r} needs a non-empty expected list",
        )
        assert isinstance(raw, list)  # noqa: S101
        locs: list[ExpectedLocation] = []
        for item in raw:
            _require(isinstance(item, Mapping), qid, "expected items must be objects")
            path, start, end = item.get("path"), item.get("start_line"), item.get("end_line")
            _require(isinstance(path, str) and bool(path), qid, "expected path missing")
            _require(
                isinstance(start, int)
                and isinstance(end, int)
                and not isinstance(start, bool)
                and not isinstance(end, bool),
                qid,
                "expected start_line and end_line must be integers",
            )
            _require(1 <= start <= end, qid, f"invalid line range [{start}, {end}]")
            locs.append(ExpectedLocation(path, start, end))
        expected = tuple(locs)
    category = record.get("category")
    _require(
        category is None or isinstance(category, str), qid, "category must be a string or null"
    )
    scenario = record.get("scenario_id")
    _require(
        scenario is None or isinstance(scenario, str), qid, "scenario_id must be a string or null"
    )
    filters = record.get("filters") or {}
    _require(isinstance(filters, Mapping), qid, "filters must be an object")
    text = record.get("text")
    return EvalQuery(
        query_id=str(qid),
        text=text if isinstance(text, str) else "",
        kind=kind,
        expected=expected,
        category=category,
        scenario_id=scenario,
        filters=dict(filters),
    )


# --- per-query metrics -----------------------------------------------------------------------


def _top_k(retrieved: Sequence[RetrievedLocation], k: int) -> list[RetrievedLocation]:
    if k < 1:
        msg = f"k must be >= 1, got {k}"
        raise ValueError(msg)
    return sorted(retrieved, key=lambda r: r.rank)[:k]


def _need_expected(expected: Sequence[ExpectedLocation]) -> None:
    if not expected:
        msg = "expected must contain at least one location for this metric"
        raise ValueError(msg)


def recall_at_k(
    expected: Sequence[ExpectedLocation], retrieved: Sequence[RetrievedLocation], k: int
) -> float:
    """Fraction of expected locations matched by at least one of the top-k results."""
    _need_expected(expected)
    top = _top_k(retrieved, k)
    covered = sum(1 for e in expected if any(locations_match(e, r) for r in top))
    return covered / len(expected)


def precision_at_k(
    expected: Sequence[ExpectedLocation], retrieved: Sequence[RetrievedLocation], k: int
) -> float:
    """Fraction of the top-k results that match any expected location.

    The denominator is ``min(k, len(retrieved))``: fewer than k results are not penalised as
    misses. With nothing retrieved the result is 0.0 (it is not excluded from the mean).
    """
    _need_expected(expected)
    top = _top_k(retrieved, k)
    if not top:
        return 0.0
    hits = sum(1 for r in top if any(locations_match(e, r) for e in expected))
    return hits / len(top)


def reciprocal_rank(
    expected: Sequence[ExpectedLocation], retrieved: Sequence[RetrievedLocation], k: int
) -> float:
    """1 / (1-based position of the first matching result within the top-k), or 0.0.

    The position is the index in rank order, so gaps in the rank numbers do not matter.
    """
    _need_expected(expected)
    for position, r in enumerate(_top_k(retrieved, k), start=1):
        if any(locations_match(e, r) for e in expected):
            return 1.0 / position
    return 0.0


def hit_at_k(
    expected: Sequence[ExpectedLocation], retrieved: Sequence[RetrievedLocation], k: int
) -> float:
    """1.0 when at least one top-k result matches at least one expected location, else 0.0."""
    _need_expected(expected)
    top = _top_k(retrieved, k)
    return 1.0 if any(locations_match(e, r) for e in expected for r in top) else 0.0


MetricFn = Callable[[Sequence[ExpectedLocation], Sequence[RetrievedLocation], int], float]

AVAILABLE_METRICS: Final[Mapping[str, MetricFn]] = {
    "recall_at_k": recall_at_k,
    "precision_at_k": precision_at_k,
    "mrr": reciprocal_rank,
    "hit_at_k": hit_at_k,
}
"""Per-query metrics for queries with expected locations. Add an entry to extend the set."""
DEFAULT_METRICS: Final = ("recall_at_k", "precision_at_k", "mrr")
"""Proposed OD-11 set. The false-positive rate on negative queries is always reported."""


def _check_tau(tau_rel: float | None) -> None:
    if tau_rel is not None and not 0.0 <= tau_rel <= 1.0:
        msg = f"tau_rel must be in [0, 1] or None, got {tau_rel}"
        raise ValueError(msg)


def is_false_positive(retrieved: Sequence[RetrievedLocation], *, tau_rel: float | None) -> bool:
    """True when any returned result has ``relevance >= tau_rel``.

    ``tau_rel`` has no default (OD-11). ``None`` is an explicit choice meaning "no threshold":
    any returned result counts as a false positive.
    """
    _check_tau(tau_rel)
    if tau_rel is None:
        return len(retrieved) > 0
    return any(r.relevance >= tau_rel for r in retrieved)


# --- aggregation -----------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


@dataclass(frozen=True)
class GroupStats:
    """Aggregates for a group of queries (all, one kind or one category).

    ``means`` covers positive queries and is ``None`` per metric when the group has none.
    ``false_positive_rate`` covers negative queries and is ``None`` when the group has none.
    """

    n_positive: int
    n_negative: int
    means: Mapping[str, float | None]
    false_positive_rate: float | None

    def to_json_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "false_positive_rate": self.false_positive_rate,
            "means": dict(self.means),
            "n_negative": self.n_negative,
            "n_positive": self.n_positive,
        }


@dataclass(frozen=True)
class EvalReport:
    """Result of :func:`evaluate`."""

    k: int
    tau_rel: float | None
    metric_names: tuple[str, ...]
    overall: GroupStats
    by_kind: Mapping[str, GroupStats]
    by_category: Mapping[str, GroupStats]
    n_queries: int
    n_evaluated: int
    missing_query_ids: tuple[str, ...]
    per_query: Mapping[str, Mapping[str, float | bool]]

    def to_json_dict(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """Return the report and its configuration as a JSON-serializable dict.

        ``config`` must contain ``tau_conf``, ``embedding_model`` and ``chunking`` (FR-21.4).
        ``k`` and ``tau_rel`` are filled in from the report. Passing a different value for
        either raises ``ValueError``. Extra keys are kept. Values must be JSON-serializable.
        """
        missing = [key for key in ("tau_conf", "embedding_model", "chunking") if key not in config]
        if missing:
            msg = f"config is missing required keys: {missing}"
            raise ValueError(msg)
        full = dict(config)
        for key, value in (("k", self.k), ("tau_rel", self.tau_rel)):
            if key in full and full[key] != value:
                msg = f"config {key}={full[key]!r} conflicts with the report ({value!r})"
                raise ValueError(msg)
            full[key] = value
        data: dict[str, Any] = {
            "by_category": {key: s.to_json_dict() for key, s in self.by_category.items()},
            "by_kind": {key: s.to_json_dict() for key, s in self.by_kind.items()},
            "config": full,
            "counts": {
                "evaluated": self.n_evaluated,
                "missing": len(self.missing_query_ids),
                "queries": self.n_queries,
            },
            "metric_names": list(self.metric_names),
            "missing_query_ids": list(self.missing_query_ids),
            "overall": self.overall.to_json_dict(),
            "per_query": {qid: dict(vals) for qid, vals in self.per_query.items()},
        }
        return dict(json.loads(self.dump(data)))

    @staticmethod
    def dump(data: Mapping[str, Any]) -> str:
        """Serialize with sorted keys and without NaN or Infinity."""
        return json.dumps(data, sort_keys=True, indent=2, allow_nan=False)

    def to_json(self, config: Mapping[str, Any]) -> str:
        """Return :meth:`to_json_dict` as a stable JSON string (sorted keys)."""
        return self.dump(self.to_json_dict(config))


def _group(
    rows: Sequence[tuple[EvalQuery, Mapping[str, float | bool]]], names: Sequence[str]
) -> GroupStats:
    positives = [vals for q, vals in rows if not q.is_negative]
    negatives = [vals for q, vals in rows if q.is_negative]
    means = {n: _mean([float(v[n]) for v in positives]) for n in names}
    fp = _mean([float(v["false_positive"]) for v in negatives])
    return GroupStats(len(positives), len(negatives), means, fp)


def evaluate(
    queries: Sequence[EvalQuery],
    results_by_query_id: Mapping[str, Sequence[RetrievedLocation]],
    *,
    k: int,
    tau_rel: float | None,
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> EvalReport:
    """Score every query that has results and aggregate.

    Positive queries (``relevant``, ``duplicate_symbol``) get the named metrics. Negative queries
    (``irrelevant``, ``insufficient_evidence``) get the false-positive flag. A query whose ID is
    absent from ``results_by_query_id`` is listed in ``missing_query_ids`` and excluded from the
    means. An empty list for a query is a real answer ("nothing retrieved") and is scored.

    Args:
        queries: Parsed queries.
        results_by_query_id: Retrieved locations per query ID.
        k: Cutoff for the positive metrics, at least 1.
        tau_rel: Relevance threshold for false positives. Required (OD-11). ``None`` means any
            returned result counts.
        metrics: Names from :data:`AVAILABLE_METRICS`.
    """
    if k < 1:
        msg = f"k must be >= 1, got {k}"
        raise ValueError(msg)
    _check_tau(tau_rel)
    unknown = [m for m in metrics if m not in AVAILABLE_METRICS]
    if unknown:
        msg = f"unknown metrics: {unknown}"
        raise ValueError(msg)
    if len({q.query_id for q in queries}) != len(queries):
        msg = "duplicate query_id in queries"
        raise ValueError(msg)
    names = tuple(metrics)
    rows: list[tuple[EvalQuery, Mapping[str, float | bool]]] = []
    missing: list[str] = []
    for q in queries:
        if q.query_id not in results_by_query_id:
            missing.append(q.query_id)
            continue
        got = results_by_query_id[q.query_id]
        vals: dict[str, float | bool]
        if q.is_negative:
            vals = {"false_positive": is_false_positive(got, tau_rel=tau_rel)}
        else:
            vals = {n: AVAILABLE_METRICS[n](q.expected, got, k) for n in names}
        rows.append((q, vals))
    by_kind = {
        kind: _group([r for r in rows if r[0].kind == kind], names)
        for kind in sorted({r[0].kind for r in rows})
    }
    cats = sorted({r[0].category or UNCATEGORIZED for r in rows})
    by_category = {
        cat: _group([r for r in rows if (r[0].category or UNCATEGORIZED) == cat], names)
        for cat in cats
    }
    return EvalReport(
        k=k,
        tau_rel=tau_rel,
        metric_names=names,
        overall=_group(rows, names),
        by_kind=by_kind,
        by_category=by_category,
        n_queries=len(queries),
        n_evaluated=len(rows),
        missing_query_ids=tuple(missing),
        per_query={q.query_id: vals for q, vals in rows},
    )
