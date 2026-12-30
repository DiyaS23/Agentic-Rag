"""Code retrieval evaluation harness (FR-21, task 10.4).

The harness RUNS an evaluation with an injected retriever. It never builds an index and never
imports an embedding model or a vector store. Those parts are blocked on task 10.1 (the real
``CodeRetriever``) and OD-2 (vector store and embedding model approval).

Flow
    ``load_queries`` -> ``run_evaluation`` (one retrieval per query, scored by
    :func:`evaluation.code_rag.metrics.evaluate`) -> ``HarnessReport.to_json`` -> ``write_report``.

Injection
    A :data:`RetrieverFactory` maps a ``scenario_id`` (``None`` for the base app) to a
    ``Retriever``.
    Expected line ranges in ``queries.jsonl`` refer to the base app, or to the base app after the
    scenario's ``patch.diff``. The factory is therefore responsible for returning a retriever over
    the matching source. Retrievers are created lazily, once per scenario ID, and cached for the
    run.

How task 10.5 plugs in the real retriever
    Write a factory that, for each scenario ID, applies the scenario patch to a copy of
    ``datasets/dev_a/java_app``, calls ``CodeIndexer.ensure_index`` and returns the real
    ``CodeRetriever`` over that index. Then call :func:`main` with ``retriever_factory=factory`` (or
    call :func:`run_evaluation` and :func:`write_report` directly). Until then the command line
    refuses to run (see :func:`main`).

Errored queries (documented aggregate rule)
    A query errors when the retriever answers with status ``error`` or when the factory or the
    retriever raises. One failing query never aborts the run. An errored query:

    * is EXCLUDED from every metric mean and from the false-positive rate. Counting it as zero
      recall would punish the retriever for an infrastructure fault, and counting a failed negative
      query as "nothing returned" would hide a fault as a pass;
    * is NOT dropped. It appears in ``errors.items`` with its ID, kind, category, scenario, the
      exception type or error code, and a bounded message. ``errors.count``, ``errors.rate``
      (errored / all queries) and the per-kind counts are reported next to the metrics, so a
      reader sees how much of the dataset the means cover.

    Messages are bounded and never contain the query text. For exceptions that are not
    ``BuildSageError`` only the type name is recorded, because arbitrary exception messages can
    carry secrets or the query.

Filters
    ``filters`` of a record map to ``CodeFilters`` (``is_test``, ``path_prefix``, ``chunk_kinds``).
    ``parse_query_record`` accepts any object, so unknown keys are ignored here. Known keys with
    the wrong type are rejected when loading.

OD-11: ``k``, ``tau_rel`` and ``tau_conf`` are always passed in. Nothing here has a default value.
Determinism: with no ``run_metadata`` the JSON is byte-identical for identical inputs. Timestamps
are only written when the caller supplies them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from buildsage.common.errors import BuildSageError
from buildsage.contracts.enums import RetrievalStatus
from buildsage.contracts.retrieval import CodeFilters, RetrievalQuery, Retriever

from .metrics import (
    DEFAULT_METRICS,
    EvalQuery,
    EvalReport,
    RetrievedLocation,
    evaluate,
    locations_match,
    parse_query_record,
    retrieved_from_response,
)

HARNESS_VERSION: Final = "1"
SCHEMA_VERSION: Final = "1"
DEFAULT_QUERIES_PATH: Final = (
    Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "retrieval" / "queries.jsonl"
)
REQUIRED_CONFIG_KEYS: Final = ("embedding_model", "chunking")
"""Keys the caller must pass. ``k``, ``tau_rel`` and ``tau_conf`` come from the arguments."""
MAX_QUERY_TEXT: Final = 8000
"""Maximum ``RetrievalQuery.text`` length of the contract."""
MAX_MESSAGE: Final = 120
"""Longest error message written to a report or an error text."""
FLOAT_DIGITS: Final = 9
BLOCKED_MESSAGE: Final = (
    "The real index-backed code retriever is not available yet (blocked on OD-2 and task 10.1). "
    "Inject a retriever factory programmatically: main(argv, retriever_factory=...)."
)
EXIT_DATA_ERROR: Final = 2
EXIT_BLOCKED: Final = 3

RetrieverFactory = Callable[[str | None], Retriever]
"""Maps a ``scenario_id`` (``None`` for the base app) to a retriever over the matching source."""


class EvaluationDataError(ValueError):
    """The dataset file or the run configuration is invalid. Messages are bounded."""


def _short(value: object, limit: int = MAX_MESSAGE) -> str:
    """One-line, bounded text. Control characters and runs of whitespace become one space."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --- loading ---------------------------------------------------------------------------------


def _code_filters(filters: Mapping[str, Any]) -> CodeFilters | None:
    """Convert the record ``filters`` object. Unknown keys are ignored. Raises ``ValueError``."""
    known = {
        key: filters[key] for key in ("is_test", "path_prefix", "chunk_kinds") if key in filters
    }
    known = {key: value for key, value in known.items() if value is not None}
    if not known:
        return None
    if "is_test" in known and not isinstance(known["is_test"], bool):
        msg = "filters.is_test must be a boolean"
        raise ValueError(msg)
    if "path_prefix" in known and not isinstance(known["path_prefix"], str):
        msg = "filters.path_prefix must be a string"
        raise ValueError(msg)
    if "chunk_kinds" in known:
        kinds = known["chunk_kinds"]
        if not isinstance(kinds, list) or not all(isinstance(x, str) and x for x in kinds):
            msg = "filters.chunk_kinds must be a list of non-empty strings"
            raise ValueError(msg)
        known["chunk_kinds"] = tuple(kinds)
    try:
        return CodeFilters(**known)
    except ValidationError as exc:
        msg = f"invalid filters ({exc.error_count()} problem(s))"
        raise ValueError(msg) from None


def load_queries(path: str | Path) -> tuple[EvalQuery, ...]:
    """Read and validate a ``queries.jsonl`` file, in file order.

    Blank lines are skipped. Every record goes through :func:`parse_query_record`, and its
    ``text`` and ``filters`` are checked.

    Raises:
        EvaluationDataError: With the line number (and the query ID when known) for unreadable
            files, malformed JSON, invalid records, duplicate query IDs and files without queries.
            Messages never echo the content of a line.
    """
    try:
        raw = Path(path).read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"cannot read queries file: {type(exc).__name__}"
        raise EvaluationDataError(msg) from None
    queries: list[EvalQuery] = []
    first_line: dict[str, int] = {}
    for number, line in enumerate(raw.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            msg = f"line {number}: malformed JSON (column {exc.colno})"
            raise EvaluationDataError(msg) from None
        if not isinstance(record, dict):
            msg = f"line {number}: record must be a JSON object"
            raise EvaluationDataError(msg)
        try:
            query = parse_query_record(record)
            text = record.get("text")
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_QUERY_TEXT:
                msg = (
                    f"malformed query record {query.query_id!r}: "
                    f"text must be 1..{MAX_QUERY_TEXT} characters"
                )
                raise ValueError(msg)
            _code_filters(query.filters)
        except ValueError as exc:
            msg = f"line {number}: {_short(exc, 200)}"
            raise EvaluationDataError(msg) from None
        if query.query_id in first_line:
            msg = (
                f"line {number}: duplicate query_id {_short(query.query_id, 80)!r} "
                f"(first seen on line {first_line[query.query_id]})"
            )
            raise EvaluationDataError(msg)
        first_line[query.query_id] = number
        queries.append(query)
    if not queries:
        msg = "queries file contains no queries"
        raise EvaluationDataError(msg)
    return tuple(queries)


def file_sha256(path: str | Path) -> str:
    """SHA-256 of the file bytes as lowercase hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- execution -------------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryError:
    """Why a query errored. ``message`` is bounded and never contains the query text."""

    error_type: str
    code: str | None
    message: str


@dataclass(frozen=True)
class QueryOutcome:
    """The result of running one query. ``error`` is set exactly when the query errored."""

    query: EvalQuery
    status: str
    retrieved: tuple[RetrievedLocation, ...] = ()
    error: QueryError | None = None


def _error_from_exception(exc: Exception) -> QueryError:
    if isinstance(exc, BuildSageError):
        return QueryError(type(exc).__name__, exc.code, _short(exc.message))
    return QueryError(type(exc).__name__, None, "an exception was raised")


class _Runner:
    """Creates retrievers lazily (once per scenario) and runs single queries."""

    def __init__(self, factory: RetrieverFactory, *, k: int, tau_rel: float | None) -> None:
        self._factory = factory
        self._k = k
        self._tau_rel = tau_rel
        self._cache: dict[str | None, Retriever | QueryError] = {}
        self.embedding_models: set[str] = set()
        self.index_versions: set[str] = set()

    def _retriever(self, scenario_id: str | None) -> Retriever | QueryError:
        if scenario_id not in self._cache:
            try:
                self._cache[scenario_id] = self._factory(scenario_id)
            except Exception as exc:
                self._cache[scenario_id] = _error_from_exception(exc)
        return self._cache[scenario_id]

    def run(self, query: EvalQuery) -> QueryOutcome:
        retriever = self._retriever(query.scenario_id)
        if isinstance(retriever, QueryError):
            return QueryOutcome(query, "error", error=retriever)
        try:
            request = RetrievalQuery(
                text=query.text,
                top_k=self._k,
                min_relevance=self._tau_rel,
                filters=_code_filters(query.filters),
                purpose=f"evaluation {query.query_id}"[:200],
            )
            response = retriever.retrieve(request)
        except Exception as exc:
            return QueryOutcome(query, "error", error=_error_from_exception(exc))
        if response.embedding_model is not None:
            self.embedding_models.add(response.embedding_model)
        if response.index_version is not None:
            self.index_versions.add(response.index_version)
        if response.status is RetrievalStatus.ERROR:
            info = response.error
            error = QueryError(
                "RetrievalError",
                info.code if info is not None else None,
                _short(info.message) if info is not None else "retriever reported an error",
            )
            return QueryOutcome(query, response.status.value, error=error)
        return QueryOutcome(
            query, response.status.value, retrieved=tuple(retrieved_from_response(response))
        )


# --- report ----------------------------------------------------------------------------------


def _normalize(value: Any) -> Any:
    """Round floats for stable output, map ``-0.0`` to ``0.0`` and reject NaN and infinity."""
    if isinstance(value, float):
        if not math.isfinite(value):
            msg = "report contains a non-finite number"
            raise ValueError(msg)
        return round(value, FLOAT_DIGITS) + 0.0
    if isinstance(value, Mapping):
        return {str(key): _normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


@dataclass(frozen=True)
class HarnessReport:
    """Result of :func:`run_evaluation`. ``outcomes`` are sorted by ``query_id``."""

    config: Mapping[str, Any]
    evaluation: EvalReport
    outcomes: tuple[QueryOutcome, ...]
    dataset_path: str | None
    dataset_sha256: str | None
    embedding_models: tuple[str, ...]
    index_versions: tuple[str, ...]
    run_metadata: Mapping[str, Any] | None = None

    @property
    def n_errors(self) -> int:
        """Number of errored queries."""
        return sum(1 for o in self.outcomes if o.error is not None)

    @property
    def error_rate(self) -> float:
        """Errored queries divided by all queries."""
        return self.n_errors / len(self.outcomes)

    def _per_query(self, outcome: QueryOutcome) -> dict[str, Any]:
        q = outcome.query
        top = sorted(outcome.retrieved, key=lambda r: r.rank)[: self.evaluation.k]
        scores = self.evaluation.per_query.get(q.query_id)
        matched = [
            {"end_line": e.end_line, "path": e.path, "start_line": e.start_line}
            for e in q.expected
            if any(locations_match(e, r) for r in top)
        ]
        return {
            "category": q.category,
            "error": None
            if outcome.error is None
            else {
                "code": outcome.error.code,
                "error_type": outcome.error.error_type,
                "message": outcome.error.message,
            },
            "false_positive": None if scores is None else scores.get("false_positive"),
            "kind": q.kind,
            "matched_expected": matched,
            "metrics": None
            if scores is None or q.is_negative
            else {name: scores[name] for name in self.evaluation.metric_names},
            "n_expected": len(q.expected),
            "n_returned": len(outcome.retrieved),
            "query_id": q.query_id,
            "retrieved": [
                {
                    "end_line": r.end_line,
                    "path": r.path,
                    "rank": r.rank,
                    "relevance": r.relevance,
                    "start_line": r.start_line,
                }
                for r in top
            ],
            "retrieval_status": outcome.status,
            "scenario_id": q.scenario_id,
        }

    def to_json_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-serializable dict (floats rounded, keys unordered)."""
        evaluation = self.evaluation.to_json_dict(self.config)
        errored = [o for o in self.outcomes if o.error is not None]
        scenario_ids = sorted(
            {o.query.scenario_id for o in self.outcomes if o.query.scenario_id is not None}
        )
        data: dict[str, Any] = {
            "aggregates": {
                "by_category": evaluation["by_category"],
                "by_kind": evaluation["by_kind"],
                "metric_names": evaluation["metric_names"],
                "overall": evaluation["overall"],
            },
            "config": evaluation["config"],
            "counts": {
                "errors": len(errored),
                "queries": len(self.outcomes),
                "scored": self.evaluation.n_evaluated,
            },
            "dataset": {"path": self.dataset_path, "sha256": self.dataset_sha256},
            "errors": {
                "by_kind": dict(sorted(Counter(o.query.kind for o in errored).items())),
                "count": len(errored),
                "items": [
                    {
                        "category": o.query.category,
                        "code": o.error.code if o.error else None,
                        "error_type": o.error.error_type if o.error else None,
                        "kind": o.query.kind,
                        "message": o.error.message if o.error else None,
                        "query_id": o.query.query_id,
                        "scenario_id": o.query.scenario_id,
                    }
                    for o in errored
                ],
                "rate": self.error_rate,
            },
            "execution": {
                "base_app_queries": sum(1 for o in self.outcomes if o.query.scenario_id is None),
                "harness_version": HARNESS_VERSION,
                "retriever": {
                    "embedding_models": list(self.embedding_models),
                    "index_versions": list(self.index_versions),
                },
                "scenario_ids": scenario_ids,
                "schema_version": SCHEMA_VERSION,
            },
            "per_query": [self._per_query(o) for o in self.outcomes],
        }
        if self.run_metadata is not None:
            data["run_metadata"] = dict(self.run_metadata)
        return dict(_normalize(json.loads(EvalReport.dump(data))))

    def to_json(self) -> str:
        """Deterministic JSON: sorted keys, no NaN, queries ordered by ``query_id``."""
        return EvalReport.dump(self.to_json_dict()) + "\n"


def _check_thresholds(tau_rel: float | None, tau_conf: float | None) -> None:
    for name, value in (("tau_rel", tau_rel), ("tau_conf", tau_conf)):
        if value is not None and not 0.0 <= value <= 1.0:
            msg = f"{name} must be in [0, 1] or None, got {value}"
            raise ValueError(msg)
    if tau_rel is not None and tau_conf is not None and tau_conf < tau_rel:
        msg = f"tau_conf ({tau_conf}) must be >= tau_rel ({tau_rel})"
        raise ValueError(msg)


def _full_config(
    config: Mapping[str, Any], *, k: int, tau_rel: float | None, tau_conf: float | None
) -> dict[str, Any]:
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        msg = f"config is missing required keys: {missing}"
        raise ValueError(msg)
    full = dict(config)
    for key, value in (("k", k), ("tau_rel", tau_rel), ("tau_conf", tau_conf)):
        if key in full and full[key] != value:
            msg = f"config {key}={full[key]!r} conflicts with the argument ({value!r})"
            raise ValueError(msg)
        full[key] = value
    return full


def run_evaluation(
    queries: Sequence[EvalQuery],
    retriever_factory: RetrieverFactory,
    *,
    k: int,
    tau_rel: float | None,
    tau_conf: float | None,
    config: Mapping[str, Any],
    run_metadata: Mapping[str, Any] | None = None,
    dataset_path: str | Path | None = None,
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> HarnessReport:
    """Run every query against the injected retriever and score the results.

    Queries run in ``query_id`` order. See the module docstring for errored queries.

    Args:
        queries: Parsed queries (see :func:`load_queries`).
        retriever_factory: Maps a scenario ID (``None`` for the base app) to a retriever.
        k: Top-k of every request and cutoff of the metrics, at least 1.
        tau_rel: Relevance threshold (OD-11). Sent as ``min_relevance`` when not ``None`` and used
            for the false-positive rate.
        tau_conf: Low-confidence threshold (OD-11). Recorded in the report. The retriever applies
            it.
        config: Must contain ``embedding_model`` and ``chunking`` (and may contain
            ``index_version``). ``k``, ``tau_rel`` and ``tau_conf`` are filled in, and a differing
            value raises ``ValueError``.
        run_metadata: Optional extra metadata (for example a timestamp) written under
            ``run_metadata``. Nothing is added when ``None``, so output stays reproducible.
        dataset_path: The queries file, recorded with its SHA-256 when given.
        metrics: Names from ``AVAILABLE_METRICS``.

    Raises:
        ValueError: For invalid arguments (``k``, thresholds, config, no queries, duplicate IDs).
    """
    if not queries:
        msg = "queries must not be empty"
        raise ValueError(msg)
    _check_thresholds(tau_rel, tau_conf)
    full_config = _full_config(config, k=k, tau_rel=tau_rel, tau_conf=tau_conf)
    ordered = sorted(queries, key=lambda q: q.query_id)
    runner = _Runner(retriever_factory, k=k, tau_rel=tau_rel)
    outcomes = tuple(runner.run(q) for q in ordered)
    scored = {o.query.query_id: o.retrieved for o in outcomes if o.error is None}
    evaluation = evaluate(ordered, scored, k=k, tau_rel=tau_rel, metrics=metrics)
    return HarnessReport(
        config=full_config,
        evaluation=evaluation,
        outcomes=outcomes,
        dataset_path=None if dataset_path is None else str(dataset_path),
        dataset_sha256=None if dataset_path is None else file_sha256(dataset_path),
        embedding_models=tuple(sorted(runner.embedding_models)),
        index_versions=tuple(sorted(runner.index_versions)),
        run_metadata=None if run_metadata is None else dict(run_metadata),
    )


def write_report(report: HarnessReport, path: str | Path) -> None:
    """Write ``report`` as JSON atomically (temporary file in the target folder + ``os.replace``).

    Parent folders are created. A failed write leaves no partial file and keeps any existing one.
    """
    target = Path(path)
    text = report.to_json()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# --- command line ----------------------------------------------------------------------------


def _tau(value: str) -> float | None:
    if value.lower() == "none":
        return None
    try:
        return float(value)
    except ValueError:
        msg = f"expected a number or 'none', got {value!r}"
        raise argparse.ArgumentTypeError(msg) from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.code_rag.run_eval",
        description="Run the code retrieval evaluation (FR-21). Thresholds have no defaults.",
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--tau-rel", type=_tau, required=True, help="number in [0, 1] or 'none'")
    parser.add_argument("--tau-conf", type=_tau, required=True, help="number in [0, 1] or 'none'")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="JSON file with embedding_model and chunking (and optionally index_version)",
    )
    return parser


def _load_config(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"cannot read config file: {type(exc).__name__}"
        raise EvaluationDataError(msg) from None
    if not isinstance(data, dict):
        msg = "config file must contain a JSON object"
        raise EvaluationDataError(msg)
    return data


def main(
    argv: Sequence[str] | None = None, *, retriever_factory: RetrieverFactory | None = None
) -> int:
    """Command line entry point. Returns the process exit code.

    Without an injected ``retriever_factory`` it exits with code 3 and :data:`BLOCKED_MESSAGE`,
    because the real index-backed retriever depends on OD-2 and task 10.1. Invalid data or
    configuration gives code 2. Argument errors exit through ``argparse`` (code 2).
    """
    args = _parser().parse_args(argv)
    if retriever_factory is None:
        print(f"error: {BLOCKED_MESSAGE}", file=sys.stderr)  # noqa: T201
        return EXIT_BLOCKED
    try:
        config = _load_config(args.config)
        queries = load_queries(args.queries)
        report = run_evaluation(
            queries,
            retriever_factory,
            k=args.k,
            tau_rel=args.tau_rel,
            tau_conf=args.tau_conf,
            config=config,
            dataset_path=args.queries,
        )
    except ValueError as exc:  # includes EvaluationDataError
        print(f"error: {_short(exc, 300)}", file=sys.stderr)  # noqa: T201
        return EXIT_DATA_ERROR
    write_report(report, args.output)
    print(  # noqa: T201
        f"wrote {args.output}: {report.evaluation.n_evaluated} scored, {report.n_errors} errored"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
