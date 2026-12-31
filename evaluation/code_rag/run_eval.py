"""Code retrieval evaluation harness (FR-21, task 10.4).

Command line (offline, no Knowledge RAG code)::

    python -m evaluation.code_rag.run_eval                      # FakeEmbedder, plumbing check
    python -m evaluation.code_rag.run_eval --embedder real --model BAAI/bge-small-en-v1.5 \
        --k 5 --tau-rel none 0.3 0.4 0.5 --tau-conf 0.6          # real model, threshold sweep

The command indexes ``datasets/dev_a`` (base app plus every scenario variant the queries use) with
the real ``CodeIndexer`` and runs the real ``CodeRetriever``. The JSON report records the
configuration, SHA-256 of the query file and of the indexed source trees, the git commit and
timestamps. The harness functions below also accept any injected retriever.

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

Real retriever (task 10.5)
    ``dataset_index.build_dataset_indexes`` applies each scenario patch to a copy of
    ``datasets/dev_a/java_app``, indexes it with ``CodeIndexer.ensure_index`` and the CLI evaluates
    the real ``CodeRetriever``. Use ``--model`` and ``--tau-rel`` (one or several values) for 10.5.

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
import dataclasses
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from buildsage.code_rag.chunking import ChunkerConfig
from buildsage.common.errors import BuildSageError
from buildsage.common.settings import load_settings
from buildsage.contracts.enums import RetrievalStatus
from buildsage.contracts.retrieval import CodeFilters, RetrievalQuery, Retriever

from .dataset_index import (
    EMBEDDER_KINDS,
    DatasetIndexes,
    build_dataset_indexes,
    build_embedder,
    chunking_config,
)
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
REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR: Final = Path("evaluation") / "results" / "code_rag"
REQUIRED_CONFIG_KEYS: Final = ("embedding_model", "chunking")
"""Keys the caller must pass. ``k``, ``tau_rel`` and ``tau_conf`` come from the arguments."""
MAX_QUERY_TEXT: Final = 8000
"""Maximum ``RetrievalQuery.text`` length of the contract."""
MAX_MESSAGE: Final = 120
"""Longest error message written to a report or an error text."""
FLOAT_DIGITS: Final = 9
EXIT_DATA_ERROR: Final = 2
EXIT_BACKEND: Final = 4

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


def report_path(path: str | Path) -> str:
    """Path as recorded in reports: relative to the repository root, else only the file name.

    Absolute machine paths never reach a report.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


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
        dataset_path=None if dataset_path is None else report_path(dataset_path),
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
        description=(
            "Index datasets/dev_a with the real Code RAG index and evaluate the real "
            "CodeRetriever (FR-21). Offline. k and the thresholds default to the Settings values "
            "(CODE_TOP_K, CODE_TAU_REL, CODE_TAU_CONF); nothing is hardcoded (OD-11)."
        ),
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"report path (default {DEFAULT_RESULTS_DIR}/<timestamp>-<model>.json)",
    )
    parser.add_argument("--k", type=int, default=None, help="top-k and metric cutoff")
    parser.add_argument(
        "--tau-rel",
        type=_tau,
        nargs="+",
        default=argparse.SUPPRESS,
        metavar="TAU",
        help="one or more numbers in [0, 1] or 'none'. Several values run a sweep",
    )
    parser.add_argument(
        "--tau-conf", type=_tau, default=argparse.SUPPRESS, help="number in [0, 1] or 'none'"
    )
    parser.add_argument("--embedder", choices=EMBEDDER_KINDS, default="fake")
    parser.add_argument(
        "--model",
        default=None,
        help="Sentence Transformers model for --embedder real (default: Settings code model)",
    )
    parser.add_argument("--index-dir", type=Path, default=None, help="default: a temporary folder")
    parser.add_argument("--max-chunk-lines", type=int, default=None)
    parser.add_argument("--max-chunk-chars", type=int, default=None)
    parser.add_argument("--window-overlap-lines", type=int, default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="only with an injected retriever factory: JSON with embedding_model and chunking",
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


def git_commit(repo_root: Path = REPO_ROOT) -> str | None:
    """HEAD commit of the repository, or ``None`` without git or outside a repository."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stdout.strip()
    return text if done.returncode == 0 and re.fullmatch(r"[0-9a-f]{40,64}", text) else None


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def tau_label(tau: float | None) -> str:
    """Text form of a threshold for file names and messages."""
    return "none" if tau is None else f"{tau:g}"


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "model"


def default_output_path(model: str, started: datetime) -> Path:
    """``evaluation/results/code_rag/<timestamp>-<model>.json``."""
    return DEFAULT_RESULTS_DIR / f"{started.strftime('%Y%m%dT%H%M%SZ')}-{_safe_name(model)}.json"


def write_runs(
    runs: Sequence[tuple[float | None, HarnessReport]], output: Path, metadata: Mapping[str, Any]
) -> list[Path]:
    """Write one report, or for a sweep one report per threshold plus a summary at ``output``.

    Returns the report paths, one per run in order (the sweep summary is not included).
    """
    if len(runs) == 1:
        write_report(runs[0][1], output)
        return [output]
    written: list[Path] = []
    entries: list[dict[str, Any]] = []
    for tau, report in runs:
        path = output.with_name(f"{output.stem}-tau{tau_label(tau)}{output.suffix}")
        write_report(report, path)
        written.append(path)
        data = report.to_json_dict()
        entries.append(
            {
                "tau_rel": tau,
                "report_file": path.name,
                "counts": data["counts"],
                "overall": data["aggregates"]["overall"],
                "by_kind": data["aggregates"]["by_kind"],
            }
        )
    first = runs[0][1].to_json_dict()
    summary = {
        "config": {k: v for k, v in first["config"].items() if k != "tau_rel"},
        "run_metadata": dict(metadata),
        "sweep": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(EvalReport.dump(summary) + "\n", encoding="utf-8")
    return written


def _chunker_from(args: argparse.Namespace) -> ChunkerConfig:
    values = {
        "max_chunk_lines": args.max_chunk_lines,
        "max_chunk_chars": args.max_chunk_chars,
        "window_overlap_lines": args.window_overlap_lines,
    }
    return ChunkerConfig(**{name: v for name, v in values.items() if v is not None})


def main(
    argv: Sequence[str] | None = None, *, retriever_factory: RetrieverFactory | None = None
) -> int:
    """Command line entry point. Returns the process exit code.

    Without ``retriever_factory`` it builds the real Code RAG index of ``datasets/dev_a`` (base app
    and every scenario variant used by the queries) and evaluates ``CodeRetriever``. A factory can
    be injected instead (tests, other retrievers). It then needs ``--config``.

    Exit codes: 0 success, 2 invalid data or options, 4 the embedder or index failed (for example
    ``EmbeddingUnavailableError`` when the embeddings extra is missing).
    """
    args = _parser().parse_args(argv)
    started = datetime.now(UTC)
    try:
        settings = load_settings(env_file=None)
        k: int = args.k if args.k is not None else settings.code_top_k
        tau_rels: list[float | None] = getattr(args, "tau_rel", [settings.code_tau_rel])
        tau_conf: float | None = getattr(args, "tau_conf", settings.code_tau_conf)
        queries = load_queries(args.queries)
        metadata: dict[str, Any] = {
            "started_at": _now(),
            "git_commit": git_commit(),
            "dataset": {"queries_sha256": file_sha256(args.queries)},
        }
        with tempfile.TemporaryDirectory(prefix="code-rag-eval-") as tmp:
            work = Path(tmp)
            indexes: DatasetIndexes | None = None
            if retriever_factory is not None:
                if args.config is None:
                    msg = "--config is required with an injected retriever factory"
                    raise EvaluationDataError(msg)
                config = _load_config(args.config)
                model_label = str(config.get("embedding_model", "injected"))
                injected = retriever_factory

                def factory_for(tau: float | None) -> RetrieverFactory:
                    return injected

            else:
                chunker = _chunker_from(args)
                embedder = build_embedder(
                    args.embedder,
                    args.model or settings.code_embedding_model,
                    batch_size=settings.embed_batch_size,
                )
                indexes = build_dataset_indexes(
                    {q.scenario_id for q in queries},
                    embedder=embedder,
                    index_dir=args.index_dir if args.index_dir is not None else work / "index",
                    work_dir=work / "variants",
                    chunker=chunker,
                )
                config = {
                    "embedder": args.embedder,
                    "embedding_model": embedder.model_name,
                    "dimension": embedder.dimension,
                    "chunking": dict(chunking_config(chunker)),
                    "index_version": indexes.index_version,
                    "scenario_variants": sorted(s for s in indexes.snapshots if s is not None),
                }
                metadata["dataset"].update(
                    source_tree_sha256=indexes.combined_tree_hash(),
                    source_trees=indexes.tree_hash_summary(),
                )
                model_label = embedder.model_name
                built = indexes

                def factory_for(tau: float | None) -> RetrieverFactory:
                    return built.retriever_factory(tau_rel=tau, tau_conf=tau_conf)

            try:
                reports = [
                    (
                        tau,
                        run_evaluation(
                            queries,
                            factory_for(tau),
                            k=k,
                            tau_rel=tau,
                            tau_conf=tau_conf,
                            config={**config, "tau_conf": tau_conf},
                            dataset_path=args.queries,
                        ),
                    )
                    for tau in tau_rels
                ]
            finally:
                if indexes is not None:
                    indexes.index.close()
        metadata["finished_at"] = _now()
        runs = [(tau, dataclasses.replace(r, run_metadata=metadata)) for tau, r in reports]
        output: Path = args.output or default_output_path(model_label, started)
        written = write_runs(runs, output, metadata)
    except BuildSageError as exc:
        print(f"error: {exc.code}: {_short(exc.message, 300)}", file=sys.stderr)  # noqa: T201
        return EXIT_BACKEND
    except ValueError as exc:  # includes EvaluationDataError
        print(f"error: {_short(exc, 300)}", file=sys.stderr)  # noqa: T201
        return EXIT_DATA_ERROR
    for (tau, report), path in zip(runs, written, strict=True):
        print(  # noqa: T201
            f"wrote {path} (tau_rel={tau_label(tau)}): "
            f"{report.evaluation.n_evaluated} scored, {report.n_errors} errored"
        )
    if len(runs) > 1:
        print(f"wrote sweep summary {output}")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
