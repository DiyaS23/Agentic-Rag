"""Tests for the code retrieval evaluation harness (task 10.4, FR-21).

All tests run offline against stub or scripted retrievers. No index, embedding model or vector
store is involved (blocked on OD-2 and task 10.1).
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from evaluation.code_rag import run_eval
from evaluation.code_rag.metrics import EvalQuery, parse_query_record
from evaluation.code_rag.run_eval import (
    BLOCKED_MESSAGE,
    EvaluationDataError,
    HarnessReport,
    load_queries,
    main,
    run_evaluation,
    write_report,
)

from buildsage.code_rag.chunking import chunk_file
from buildsage.code_rag.filtering import FileFilter
from buildsage.code_rag.metadata import build_chunk_record
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.common.errors import BuildSageError
from buildsage.contracts.enums import RetrievalStatus, SourceType
from buildsage.contracts.evidence import CodeRef
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    CodeFilters,
    CodeResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    RetrievalResult,
    Retriever,
)
from buildsage.contracts.testing.stub_retrievers import CorpusEntry, StubCodeRetriever
from tests.datasets.test_dev_a_dataset import apply_unified_diff

DATASET = Path(__file__).resolve().parents[2] / "datasets" / "dev_a"
QUERIES_FILE = DATASET / "retrieval" / "queries.jsonl"
REPO = RepositoryRef.parse("acme/orders")
SHA = "abc1234def5678"
A = "src/A.java"
B = "src/B.java"
C = "src/C.java"
K = 3
TAU_REL = 0.5
TAU_CONF = 0.7
CONFIG: dict[str, Any] = {
    "embedding_model": "fake",
    "chunking": {"max_lines": 60},
    "index_version": "v1",
}


def _run(queries: list[EvalQuery], factory: Any, **kwargs: Any) -> HarnessReport:
    options: dict[str, Any] = {"k": K, "tau_rel": TAU_REL, "tau_conf": TAU_CONF, "config": CONFIG}
    options.update(kwargs)
    return run_evaluation(queries, factory, **options)


# --- scripted retriever ----------------------------------------------------------------------


def result(rank: int, path: str, start: int, end: int, relevance: float) -> RetrievalResult:
    return RetrievalResult(
        result_id=f"chunk-{rank}",
        source_type=SourceType.CODE,
        content="code",
        evidence_ref=CodeRef(
            repository="acme/orders", commit_sha="a" * 40, path=path, start_line=start, end_line=end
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


def response(*hits: tuple[str, int, int, float]) -> RetrievalResponse:
    """A response with (path, start, end, relevance) hits. No hits gives no_relevant_results."""
    results = tuple(result(i, p, s, e, r) for i, (p, s, e, r) in enumerate(hits, 1))
    return RetrievalResponse(
        status=RetrievalStatus.SUCCESS if results else RetrievalStatus.NO_RELEVANT_RESULTS,
        results=results,
        query_echo=RetrievalQuery(text="q", top_k=K),
        embedding_model="fake",
        index_version="v1",
        thresholds_applied=AppliedThresholds(top_k=K, tau_rel=0.3, tau_conf=TAU_CONF),
    )


def error_response() -> RetrievalResponse:
    return RetrievalResponse(
        status=RetrievalStatus.ERROR,
        query_echo=RetrievalQuery(text="q", top_k=K),
        thresholds_applied=AppliedThresholds(top_k=K),
        error=ErrorInfo(
            code="index.unavailable", message="index missing", component="t", retryable=True
        ),
    )


class ScriptedRetriever:
    """Answers by query ID (read from ``purpose``). A scripted exception is raised."""

    def __init__(self, script: Mapping[str, RetrievalResponse | Exception]) -> None:
        self.script = script
        self.requests: list[RetrievalQuery] = []

    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        self.requests.append(query)
        assert query.purpose is not None
        scripted = self.script[query.purpose.removeprefix("evaluation ")]
        if isinstance(scripted, Exception):
            raise scripted
        return scripted


def query(
    qid: str,
    kind: str = "relevant",
    expected: list[tuple[str, int, int]] | None = None,
    category: str | None = None,
    scenario_id: str | None = None,
    filters: dict[str, Any] | None = None,
) -> EvalQuery:
    record: dict[str, Any] = {
        "query_id": qid,
        "text": f"text of {qid}",
        "kind": kind,
        "category": category,
        "scenario_id": scenario_id,
        "filters": filters or {},
        "expected": "none"
        if kind in {"irrelevant", "insufficient_evidence"}
        else [{"path": p, "start_line": s, "end_line": e} for p, s, e in expected or []],
    }
    return parse_query_record(record)


# The hand-computed set (k=3, tau_rel=0.5). Metrics per query:
#   c1 complete match           recall 1,   precision 1,   mrr 1
#   c2 partial (1 of 2, rank 2) recall 1/2, precision 1/3, mrr 1/2
#   c3 wrong path / no overlap  0, 0, 0
#   c4 empty retrieval          0, 0, 0
#   c5 duplicate_symbol         recall 1/2, precision 1, mrr 1
#   n1 irrelevant, nothing returned          -> not a false positive
#   n2 irrelevant, result at tau_rel (0.5)   -> false positive
#   n3 insufficient_evidence, nothing        -> not a false positive
#   n4 irrelevant, result 0.4 < tau_rel      -> not a false positive
SET: list[tuple[EvalQuery, RetrievalResponse]] = [
    (
        query("c1", expected=[(A, 10, 20)], category="unit_test"),
        response((A, 12, 15, 0.9)),
    ),
    (
        query("c2", expected=[(A, 10, 20), (B, 1, 5)], category="unit_test"),
        response((C, 1, 9, 0.9), (B, 3, 4, 0.8), (A, 30, 40, 0.7)),
    ),
    (
        query("c3", expected=[(A, 10, 20)], category="docker_build"),
        response((B, 10, 20, 0.9), (A, 21, 30, 0.8)),
    ),
    (query("c4", expected=[(A, 10, 20)]), response()),
    (
        query("c5", kind="duplicate_symbol", expected=[(A, 1, 5), (B, 1, 5)], category="unit_test"),
        response((B, 2, 3, 0.9)),
    ),
    (query("n1", kind="irrelevant"), response()),
    (query("n2", kind="irrelevant"), response((A, 1, 2, 0.5))),
    (query("n3", kind="insufficient_evidence", category="config_env"), response()),
    (query("n4", kind="irrelevant", category="config_env"), response((A, 1, 2, 0.4))),
]


def scripted_report(**kwargs: Any) -> tuple[HarnessReport, ScriptedRetriever]:
    retriever = ScriptedRetriever({q.query_id: r for q, r in SET})
    return _run([q for q, _ in SET], lambda _scenario: retriever, **kwargs), retriever


def per_query(report: HarnessReport) -> dict[str, dict[str, Any]]:
    return {row["query_id"]: row for row in report.to_json_dict()["per_query"]}


# --- scripted metrics ------------------------------------------------------------------------


def test_scripted_per_query_metrics_hand_computed() -> None:
    rows = per_query(scripted_report()[0])
    expected = {
        "c1": (1.0, 1.0, 1.0),
        "c2": (0.5, 1 / 3, 0.5),
        "c3": (0.0, 0.0, 0.0),
        "c4": (0.0, 0.0, 0.0),
        "c5": (0.5, 1.0, 1.0),
    }
    for qid, (recall, precision, mrr) in expected.items():
        metrics = rows[qid]["metrics"]
        assert metrics["recall_at_k"] == pytest.approx(recall), qid
        assert metrics["precision_at_k"] == pytest.approx(precision), qid
        assert metrics["mrr"] == pytest.approx(mrr), qid
        assert rows[qid]["false_positive"] is None


def test_scripted_matched_expected_status_and_counts() -> None:
    rows = per_query(scripted_report()[0])
    assert rows["c1"]["matched_expected"] == [{"end_line": 20, "path": A, "start_line": 10}]
    assert [m["path"] for m in rows["c2"]["matched_expected"]] == [B]
    assert rows["c3"]["matched_expected"] == []
    assert rows["c4"]["retrieval_status"] == "no_relevant_results"
    assert rows["c4"]["n_returned"] == 0
    assert rows["c2"]["n_returned"] == 3
    assert rows["c1"]["retrieval_status"] == "success"


def test_scripted_negative_queries_false_positives() -> None:
    rows = per_query(scripted_report()[0])
    assert rows["n1"]["false_positive"] is False  # nothing returned
    assert rows["n2"]["false_positive"] is True  # relevance 0.5 >= tau_rel 0.5
    assert rows["n3"]["false_positive"] is False
    assert rows["n4"]["false_positive"] is False  # 0.4 is below tau_rel
    assert rows["n2"]["metrics"] is None


def test_aggregates_overall_per_kind_and_per_category() -> None:
    agg = scripted_report()[0].to_json_dict()["aggregates"]
    overall = agg["overall"]
    assert overall["n_positive"] == 5
    assert overall["n_negative"] == 4
    assert overall["means"]["recall_at_k"] == pytest.approx((1 + 0.5 + 0 + 0 + 0.5) / 5)
    assert overall["means"]["precision_at_k"] == pytest.approx((1 + 1 / 3 + 0 + 0 + 1) / 5)
    assert overall["means"]["mrr"] == pytest.approx((1 + 0.5 + 0 + 0 + 1) / 5)
    assert overall["false_positive_rate"] == pytest.approx(1 / 4)

    by_kind = agg["by_kind"]
    assert by_kind["relevant"]["means"]["recall_at_k"] == pytest.approx(1.5 / 4)
    assert by_kind["duplicate_symbol"]["means"]["precision_at_k"] == pytest.approx(1.0)
    assert by_kind["irrelevant"]["false_positive_rate"] == pytest.approx(1 / 3)
    assert by_kind["insufficient_evidence"]["false_positive_rate"] == 0.0
    assert by_kind["insufficient_evidence"]["means"]["recall_at_k"] is None

    by_cat = agg["by_category"]
    assert by_cat["unit_test"]["means"]["recall_at_k"] == pytest.approx((1 + 0.5 + 0.5) / 3)
    assert by_cat["unit_test"]["means"]["mrr"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert by_cat["docker_build"]["means"]["recall_at_k"] == 0.0
    assert by_cat["uncategorized"]["n_positive"] == 1  # c4
    assert by_cat["uncategorized"]["false_positive_rate"] == pytest.approx(0.5)  # n1, n2
    assert by_cat["config_env"]["n_negative"] == 2
    assert by_cat["config_env"]["false_positive_rate"] == 0.0


def test_requests_carry_k_threshold_and_filters() -> None:
    queries = [
        query(
            "f1",
            expected=[(A, 1, 2)],
            filters={"is_test": True, "path_prefix": "src/", "chunk_kinds": ["method"], "other": 1},
        ),
        query("f2", expected=[(A, 1, 2)]),
    ]
    retriever = ScriptedRetriever({"f1": response(), "f2": response()})
    _run(queries, lambda _s: retriever)
    first, second = retriever.requests
    assert (first.top_k, first.min_relevance, first.text) == (K, TAU_REL, "text of f1")
    assert first.filters == CodeFilters(is_test=True, path_prefix="src/", chunk_kinds=("method",))
    assert second.filters is None
    retriever.requests.clear()
    _run(queries, lambda _s: retriever, tau_rel=None, tau_conf=None)
    assert all(r.min_relevance is None for r in retriever.requests)


def test_retrievers_are_created_lazily_once_per_scenario() -> None:
    calls: list[str | None] = []
    retriever = ScriptedRetriever({q: response() for q in ("a", "b", "c", "d")})

    def factory(scenario: str | None) -> Retriever:
        calls.append(scenario)
        return retriever

    queries = [
        query("a", expected=[(A, 1, 2)], scenario_id="s1"),
        query("b", expected=[(A, 1, 2)], scenario_id="s2"),
        query("c", expected=[(A, 1, 2)], scenario_id="s1"),
        query("d", expected=[(A, 1, 2)]),
    ]
    report = _run(queries, factory)
    assert sorted(calls, key=str) == [None, "s1", "s2"]
    execution = report.to_json_dict()["execution"]
    assert execution["scenario_ids"] == ["s1", "s2"]
    assert execution["base_app_queries"] == 1


# --- errors ----------------------------------------------------------------------------------


def error_set() -> tuple[HarnessReport, dict[str, int]]:
    script: dict[str, RetrievalResponse | Exception] = {
        "ok": response((A, 10, 20, 0.9)),
        "resp_err": error_response(),
        "raises": RuntimeError("secret-token-123 while handling text of raises"),
        "typed": BuildSageError("typed failure", code="x.typed"),
        "bad1": response((A, 10, 20, 0.9)),
        "bad2": response((A, 10, 20, 0.9)),
    }
    retriever = ScriptedRetriever(script)
    calls = {"bad": 0}

    def factory(scenario: str | None) -> Retriever:
        if scenario == "bad":
            calls["bad"] += 1
            raise OSError("secret-path /home/user/key")
        return retriever

    queries = [
        query("ok", expected=[(A, 10, 20)], category="unit_test"),
        query("resp_err", expected=[(A, 10, 20)]),
        query("raises", kind="irrelevant"),
        query("typed", expected=[(A, 10, 20)]),
        query("bad1", expected=[(A, 10, 20)], scenario_id="bad"),
        query("bad2", kind="irrelevant", scenario_id="bad"),
    ]
    return _run(queries, factory), calls


def test_errors_are_recorded_per_query_and_the_run_continues() -> None:
    report, calls = error_set()
    rows = per_query(report)
    assert rows["ok"]["error"] is None
    assert rows["ok"]["metrics"]["recall_at_k"] == 1.0
    assert rows["resp_err"]["retrieval_status"] == "error"
    assert rows["resp_err"]["error"] == {
        "code": "index.unavailable",
        "error_type": "RetrievalError",
        "message": "index missing",
    }
    assert rows["raises"]["error"]["error_type"] == "RuntimeError"
    assert rows["typed"]["error"] == {
        "code": "x.typed",
        "error_type": "BuildSageError",
        "message": "typed failure",
    }
    assert rows["bad1"]["error"]["error_type"] == "OSError"
    assert rows["bad2"]["error"]["error_type"] == "OSError"
    assert calls["bad"] == 1  # a failing factory is also cached
    for qid in ("resp_err", "raises", "typed", "bad1", "bad2"):
        assert rows[qid]["metrics"] is None
        assert rows[qid]["false_positive"] is None


def test_errors_are_excluded_from_means_and_counted_in_the_error_rate() -> None:
    data = error_set()[0].to_json_dict()
    assert data["counts"] == {"errors": 5, "queries": 6, "scored": 1}
    assert data["errors"]["count"] == 5
    assert data["errors"]["rate"] == pytest.approx(5 / 6)
    assert data["errors"]["by_kind"] == {"irrelevant": 2, "relevant": 3}
    assert [item["query_id"] for item in data["errors"]["items"]] == [
        "bad1",
        "bad2",
        "raises",
        "resp_err",
        "typed",
    ]
    overall = data["aggregates"]["overall"]
    assert (overall["n_positive"], overall["n_negative"]) == (1, 0)
    assert overall["means"]["recall_at_k"] == 1.0  # errored queries are not zero recall
    assert overall["false_positive_rate"] is None  # and not "no false positive"


def test_exception_messages_are_not_echoed() -> None:
    text = error_set()[0].to_json()
    assert "secret" not in text
    assert "Traceback" not in text
    assert "/home/user" not in text


def test_long_error_messages_are_bounded() -> None:
    long = RetrievalResponse(
        status=RetrievalStatus.ERROR,
        query_echo=RetrievalQuery(text="q", top_k=K),
        thresholds_applied=AppliedThresholds(top_k=K),
        error=ErrorInfo(code="x", message="word " * 300, component="t", retryable=False),
    )
    report = _run([query("q", expected=[(A, 1, 2)])], lambda _s: ScriptedRetriever({"q": long}))
    assert len(report.to_json_dict()["errors"]["items"][0]["message"]) <= run_eval.MAX_MESSAGE


def test_all_queries_errored_still_reports() -> None:
    report = _run(
        [query("q", expected=[(A, 1, 2)])], lambda _s: ScriptedRetriever({"q": error_response()})
    )
    data = report.to_json_dict()
    assert data["errors"]["rate"] == 1.0
    assert data["aggregates"]["overall"]["means"]["recall_at_k"] is None


# --- identity, config, argument checks ------------------------------------------------------


def test_config_and_retriever_identity_are_recorded() -> None:
    data = scripted_report()[0].to_json_dict()
    assert data["config"] == {**CONFIG, "k": K, "tau_rel": TAU_REL, "tau_conf": TAU_CONF}
    assert data["execution"]["retriever"] == {
        "embedding_models": ["fake"],
        "index_versions": ["v1"],
    }
    assert data["execution"]["harness_version"] == run_eval.HARNESS_VERSION
    assert data["execution"]["schema_version"] == run_eval.SCHEMA_VERSION


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"config": {"embedding_model": "m"}}, "missing required keys"),
        ({"config": {**CONFIG, "k": 99}}, "conflicts"),
        ({"k": 0}, "k must be"),
        ({"tau_rel": 1.5}, "tau_rel"),
        ({"tau_rel": 0.8, "tau_conf": 0.5}, "tau_conf"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _run([query("q", expected=[(A, 1, 2)])], lambda _s: ScriptedRetriever({}), **kwargs)


def test_empty_queries_are_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        _run([], lambda _s: ScriptedRetriever({}))


# --- loading and validation ------------------------------------------------------------------

GOOD = {
    "query_id": "q1",
    "text": "t",
    "kind": "relevant",
    "category": None,
    "scenario_id": None,
    "expected": [{"path": A, "start_line": 1, "end_line": 2}],
}


def write_lines(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "queries.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def j(**changes: Any) -> str:
    record = {**GOOD, **changes}
    return json.dumps({k: v for k, v in record.items() if v is not ...})


def test_load_queries_skips_blank_lines_and_keeps_text(tmp_path: Path) -> None:
    path = write_lines(tmp_path, "", j(), "   ", j(query_id="q2"))
    loaded = load_queries(path)
    assert [q.query_id for q in loaded] == ["q1", "q2"]
    assert loaded[0].text == "t"


@pytest.mark.parametrize(
    ("lines", "line_no", "needle"),
    [
        ([j(), "{not json"], 2, "malformed JSON"),
        ([j(), "[1, 2]"], 2, "JSON object"),
        ([j(expected=...)], 1, "q1"),
        ([j(text=...)], 1, "text"),
        ([j(text="  ")], 1, "text"),
        ([j(), j(query_id="q2", kind="bogus")], 2, "unknown kind"),
        (
            [j(), j(query_id="q2", expected=[{"path": A, "start_line": 5, "end_line": 2}])],
            2,
            "invalid line range",
        ),
        (
            [j(), j(query_id="q2", expected=[{"path": A, "start_line": 0, "end_line": 2}])],
            2,
            "range",
        ),
        ([j(), j(query_id="q2"), j(query_id="q3"), j(query_id="q1")], 4, "duplicate query_id"),
        ([j(filters={"is_test": "yes"})], 1, "is_test"),
        ([j(filters={"chunk_kinds": "method"})], 1, "chunk_kinds"),
    ],
)
def test_invalid_data_is_rejected_with_the_line_number(
    tmp_path: Path, lines: list[str], line_no: int, needle: str
) -> None:
    with pytest.raises(EvaluationDataError, match=rf"line {line_no}: .*{needle}"):
        load_queries(write_lines(tmp_path, *lines))


def test_empty_and_missing_files_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="no queries"):
        load_queries(empty)
    with pytest.raises(EvaluationDataError, match="cannot read"):
        load_queries(tmp_path / "missing.jsonl")


def test_data_errors_do_not_echo_line_content(tmp_path: Path) -> None:
    big = "x" * 5000
    with pytest.raises(EvaluationDataError) as info:
        load_queries(write_lines(tmp_path, f"{{{big}"))
    assert big not in str(info.value)
    with pytest.raises(EvaluationDataError) as info:
        load_queries(write_lines(tmp_path, j(kind=big)))
    assert len(str(info.value)) < 400


def test_evaluation_data_error_is_a_value_error() -> None:
    assert issubclass(EvaluationDataError, ValueError)


def test_real_queries_file_loads() -> None:
    loaded = load_queries(QUERIES_FILE)
    assert len(loaded) == len(QUERIES_FILE.read_text("utf-8").splitlines())
    assert all(q.text for q in loaded)


# --- determinism -----------------------------------------------------------------------------


def test_two_runs_are_byte_identical_and_sorted() -> None:
    first = scripted_report()[0].to_json()
    assert first == scripted_report()[0].to_json()
    assert "NaN" not in first
    ids = [row["query_id"] for row in json.loads(first)["per_query"]]
    assert ids == sorted(ids)
    keys = [line for line in first.splitlines() if line.startswith('  "')]
    assert keys == sorted(keys)


def test_output_is_stable_under_query_order_in_the_file(tmp_path: Path) -> None:
    lines = QUERIES_FILE.read_text("utf-8").splitlines()
    shuffled = lines[:]
    random.Random(7).shuffle(shuffled)
    assert shuffled != lines

    def run(path: Path) -> str:
        return _run(
            list(load_queries(path)),
            lambda _s: StubCodeRetriever(),
            config=CONFIG,
        ).to_json()

    assert run(write_lines(tmp_path, *lines)) == run(write_lines(tmp_path, *shuffled))


def test_dataset_sha256_and_run_metadata(tmp_path: Path) -> None:
    path = QUERIES_FILE
    retriever = lambda _s: StubCodeRetriever()  # noqa: E731
    queries = list(load_queries(path))
    plain = _run(queries, retriever, dataset_path=path).to_json_dict()
    assert plain["dataset"] == {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    assert "run_metadata" not in plain
    assert _run(queries, retriever).to_json_dict()["dataset"] == {"path": None, "sha256": None}
    stamped = _run(queries, retriever, run_metadata={"timestamp": "2025-01-01T00:00:00Z"})
    assert stamped.to_json_dict()["run_metadata"] == {"timestamp": "2025-01-01T00:00:00Z"}


# --- full dataset against a stub -------------------------------------------------------------


def build_corpus(app: Path) -> list[CorpusEntry]:
    included = FileFilter().filter(LocalDirectorySource(REPO, SHA, app)).included
    entries: list[CorpusEntry] = []
    for file in included:
        for chunk in chunk_file(file):
            record = build_chunk_record(
                chunk, repository=REPO, commit_sha=SHA, embedding_model="m", index_version="v"
            )
            entries.append(
                CorpusEntry(
                    entry_id=record.chunk_id,
                    content=record.text,
                    evidence_ref=record.code_ref,
                    metadata=record.metadata,
                )
            )
    return entries


def test_full_dataset_against_a_stub_retriever(tmp_path: Path) -> None:
    def factory(scenario: str | None) -> Retriever:
        app = tmp_path / (scenario or "base") / "app"
        shutil.copytree(DATASET / "java_app", app)
        if scenario is not None:
            diff = (DATASET / "scenarios" / scenario / "patch.diff").read_text(encoding="utf-8")
            apply_unified_diff(app, diff)
        return StubCodeRetriever(build_corpus(app))

    queries = load_queries(QUERIES_FILE)
    report = run_evaluation(
        queries,
        factory,
        k=5,
        tau_rel=0.2,
        tau_conf=0.5,
        config=CONFIG,
        dataset_path=QUERIES_FILE,
    )
    data = report.to_json_dict()
    rows = data["per_query"]
    assert len(rows) == len(queries) == data["counts"]["queries"]
    assert data["counts"]["scored"] + data["counts"]["errors"] == len(queries)
    assert data["counts"]["errors"] == 0
    assert {row["query_id"] for row in rows} == {q.query_id for q in queries}
    means = data["aggregates"]["overall"]["means"]
    assert all(0.0 <= value <= 1.0 for value in means.values())
    assert 0.0 <= data["aggregates"]["overall"]["false_positive_rate"] <= 1.0
    for row in rows:
        for value in (row["metrics"] or {}).values():
            assert 0.0 <= value <= 1.0
    assert data["execution"]["retriever"]["embedding_models"] == ["fake-embedder-v1"]
    assert report.to_json() == json.dumps(data, sort_keys=True, indent=2) + "\n"


# --- writing ---------------------------------------------------------------------------------


def test_write_report_is_atomic_and_creates_parents(tmp_path: Path) -> None:
    report = scripted_report()[0]
    target = tmp_path / "nested" / "out" / "report.json"
    write_report(report, target)
    assert target.read_text(encoding="utf-8") == report.to_json()
    write_report(report, target)  # overwrite
    assert sorted(p.name for p in target.parent.iterdir()) == ["report.json"]


def test_failed_write_keeps_the_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    target.write_text("old", encoding="utf-8")
    broken = _run(
        [query("q", expected=[(A, 1, 2)])],
        lambda _s: ScriptedRetriever({"q": response()}),
        run_metadata={"bad": object()},
    )
    with pytest.raises(TypeError):
        write_report(broken, target)
    assert target.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]


# --- command line ----------------------------------------------------------------------------


def cli_args(tmp_path: Path, queries: Path) -> list[str]:
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    return [
        "--queries", str(queries),
        "--output", str(tmp_path / "out" / "report.json"),
        "--k", "3",
        "--tau-rel", "0.5",
        "--tau-conf", "0.7",
        "--config", str(config),
    ]  # fmt: skip


def test_cli_without_a_factory_is_blocked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(cli_args(tmp_path, QUERIES_FILE))
    assert code != 0
    err = capsys.readouterr().err
    assert BLOCKED_MESSAGE in err
    assert "OD-2" in err
    assert not (tmp_path / "out").exists()


def test_cli_requires_explicit_thresholds(tmp_path: Path) -> None:
    args = cli_args(tmp_path, QUERIES_FILE)
    del args[args.index("--tau-rel") : args.index("--tau-rel") + 2]
    with pytest.raises(SystemExit) as info:
        main(args)
    assert info.value.code != 0


def test_cli_with_an_injected_factory_writes_the_report(tmp_path: Path) -> None:
    queries = write_lines(tmp_path, j(), j(query_id="q2"))
    retriever = ScriptedRetriever({"q1": response((A, 1, 2, 0.9)), "q2": response()})
    code = main(cli_args(tmp_path, queries), retriever_factory=lambda _s: retriever)
    assert code == 0
    data = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert data["counts"] == {"errors": 0, "queries": 2, "scored": 2}
    assert data["dataset"]["sha256"] == hashlib.sha256(queries.read_bytes()).hexdigest()


def test_cli_reports_invalid_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    queries = write_lines(tmp_path, "{broken")
    code = main(cli_args(tmp_path, queries), retriever_factory=lambda _s: ScriptedRetriever({}))
    assert code == run_eval.EXIT_DATA_ERROR
    assert "line 1" in capsys.readouterr().err


# --- independence ----------------------------------------------------------------------------


def test_harness_imports_only_allowed_modules() -> None:
    source = Path(run_eval.__file__).read_text(encoding="utf-8")
    for forbidden in ("knowledge_rag", "knowledge_retrieval", "fix_recommendation", "chromadb"):
        assert forbidden not in source
    assert "sentence_transformers" not in source
