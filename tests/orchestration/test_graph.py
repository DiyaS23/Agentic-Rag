"""Graph definition with fake nodes (task 23.3): order, branches, routing, failures, budget."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from buildsage.common.errors import NotFoundError
from buildsage.common.settings import load_settings
from buildsage.contracts.enums import (
    AgentStatus,
    ClassificationOutcome,
    FailureCategory,
    InvestigationStatus,
    SupportLevel,
)
from buildsage.contracts.pipeline import CategoryCandidate
from buildsage.contracts.report import InvestigationRequest
from buildsage.contracts.testing.factories import (
    INVESTIGATION_ID,
    JOB_ID,
    REPOSITORY,
    RUN_ID,
    code_evidence_item,
    knowledge_evidence_item,
    log_evidence_item,
    make_agent_output,
    make_code_investigation_output,
    make_failed_job,
    make_failure_classification,
    make_knowledge_retrieval_output,
    make_log_analysis_output,
    make_log_segment,
    make_processed_log,
    make_synthesis_output,
    make_workflow_run,
)
from buildsage.orchestration import routing as r
from buildsage.orchestration.graph import (
    CLOSING_STEP_RESERVE,
    NODE_SPECS,
    RECURSION_LIMIT,
    build_graph,
    run_investigation,
)
from buildsage.orchestration.partial import partial_status
from buildsage.orchestration.state import InvestigationState, initial_state
from buildsage.orchestration.wrapper import NodeFn

SUPPORTED_PATH = [
    "validate_request",
    "fetch_run",
    "collect_jobs_and_logs",
    "preprocess_logs",
    "classify_failures",
    "analyze_logs",
    "investigate_code",
    "retrieve_knowledge",
    "join_evidence",
    "synthesize_root_causes",
    "recommend_fixes",
    "validate_evidence",
    "generate_report",
    "persist_investigation",
]


class Fakes:
    """Fake node functions that record their calls and the keys they were given."""

    def __init__(self, **scenario: Any) -> None:
        self.calls: list[str] = []
        self.seen: dict[str, set[str]] = {}
        self.lock = threading.Lock()
        self.scenario: dict[str, Any] = {
            "run": make_workflow_run(),
            "jobs": {JOB_ID: make_failed_job()},
            "processed": {JOB_ID: make_processed_log()},
            "classification": make_failure_classification(),
            "valid": True,
            **scenario,
        }
        self.barrier = threading.Barrier(2, timeout=5)
        self.raises: dict[str, Exception] = {}

    def _record(self, name: str, state: InvestigationState) -> None:
        with self.lock:
            self.calls.append(name)
            self.seen[name] = set(state)
        if name in self.raises:
            raise self.raises[name]

    def nodes(self) -> dict[str, NodeFn]:
        return {name: self._make(name) for name in NODE_SPECS}

    def _make(self, name: str) -> NodeFn:
        behave: Callable[[InvestigationState], Mapping[str, Any]] = getattr(self, f"_{name}")

        def fn(state: InvestigationState) -> Mapping[str, Any]:
            self._record(name, state)
            return behave(state)

        return fn

    # ---- behaviours (one per node)
    def _validate_request(self, state: InvestigationState) -> Mapping[str, Any]:
        if not self.scenario["valid"]:
            raise NotFoundError("invalid request")
        return {"status": InvestigationStatus.RUNNING}

    def _fetch_run(self, state: InvestigationState) -> Mapping[str, Any]:
        run = self.scenario["run"]
        return {} if run is None else {"run": run}

    def _collect_jobs_and_logs(self, state: InvestigationState) -> Mapping[str, Any]:
        return {"jobs": self.scenario["jobs"], "evidence": {}}

    def _preprocess_logs(self, state: InvestigationState) -> Mapping[str, Any]:
        item = log_evidence_item()
        return {"processed": self.scenario["processed"], "evidence": {item.evidence_id: item}}

    def _classify_failures(self, state: InvestigationState) -> Mapping[str, Any]:
        c = self.scenario["classification"]
        return {"classifications": {} if c is None else {c.job_id: c}}

    def _analyze_logs(self, state: InvestigationState) -> Mapping[str, Any]:
        return {"log_analysis": {JOB_ID: make_agent_output("log", make_log_analysis_output())}}

    def _investigate_code(self, state: InvestigationState) -> Mapping[str, Any]:
        if "retrieve_knowledge" in self.scenario.get("expected_parallel", ()):
            self.barrier.wait()
        item = code_evidence_item()
        out = make_agent_output("code", make_code_investigation_output())
        return {"code_investigation": {JOB_ID: out}, "evidence": {item.evidence_id: item}}

    def _retrieve_knowledge(self, state: InvestigationState) -> Mapping[str, Any]:
        if "retrieve_knowledge" in self.scenario.get("expected_parallel", ()):
            self.barrier.wait()
        item = knowledge_evidence_item()
        out = make_agent_output("knowledge", make_knowledge_retrieval_output())
        return {"knowledge": {JOB_ID: out}, "evidence": {item.evidence_id: item}}

    def _join_evidence(self, state: InvestigationState) -> Mapping[str, Any]:
        return {}

    def _synthesize_root_causes(self, state: InvestigationState) -> Mapping[str, Any]:
        return {"synthesis": make_synthesis_output()}

    def _recommend_fixes(self, state: InvestigationState) -> Mapping[str, Any]:
        return {}

    def _validate_evidence(self, state: InvestigationState) -> Mapping[str, Any]:
        return {}

    def _generate_report(self, state: InvestigationState) -> Mapping[str, Any]:
        return {"status": InvestigationStatus.COMPLETED}

    def _persist_investigation(self, state: InvestigationState) -> Mapping[str, Any]:
        return {}

    def _finalize_error(self, state: InvestigationState) -> Mapping[str, Any]:
        return {"status": InvestigationStatus.FAILED}


def make_ambiguous() -> Any:
    cands = tuple(
        CategoryCandidate(category=c, evidence_ids=(make_log_segment().segment_id,))
        for c in (FailureCategory.UNIT_TEST, FailureCategory.CONFIG_ENV)
    )
    return make_failure_classification(
        outcome=ClassificationOutcome.AMBIGUOUS, category=None, candidates=cands
    )


def run(fakes: Fakes, **settings: Any) -> InvestigationState:
    graph = build_graph(fakes.nodes(), load_settings(env_file=None, **settings))
    request = InvestigationRequest(repository=REPOSITORY, run_id=RUN_ID)
    return run_investigation(graph, initial_state(INVESTIGATION_ID, request))


def order(fakes: Fakes) -> list[str]:
    return fakes.calls


# --------------------------------------------------------------------------- happy path
def test_supported_path_runs_every_node_in_order() -> None:
    fakes = Fakes(expected_parallel=("retrieve_knowledge",))
    final = run(fakes)

    assert fakes.calls[:6] == SUPPORTED_PATH[:6]
    assert set(fakes.calls[6:8]) == {"investigate_code", "retrieve_knowledge"}
    assert fakes.calls[8:] == SUPPORTED_PATH[8:]
    assert [s.name for s in final["step_records"]][-1] == "persist_investigation"
    assert final["step_count"] == len(SUPPORTED_PATH) == len(final["step_records"])
    assert final["status"] is InvestigationStatus.COMPLETED
    assert not final.get("errors")


def test_code_and_knowledge_branches_run_in_the_same_superstep_with_disjoint_keys() -> None:
    # Each branch blocks on a 2-party barrier: it only returns if the other runs concurrently.
    fakes = Fakes(expected_parallel=("retrieve_knowledge",))
    final = run(fakes)

    assert not final.get("errors")
    assert set(final["code_investigation"]) == {JOB_ID} == set(final["knowledge"])
    assert NODE_SPECS["investigate_code"].writes - {"evidence"} == {"code_investigation"}
    assert NODE_SPECS["retrieve_knowledge"].writes - {"evidence"} == {"knowledge"}
    assert {code_evidence_item().evidence_id, knowledge_evidence_item().evidence_id} <= set(
        final["evidence"]
    )


def test_each_node_receives_only_its_declared_slice() -> None:
    fakes = Fakes()
    run(fakes)
    for name, keys in fakes.seen.items():
        assert keys <= NODE_SPECS[name].reads, name


def test_fix_runs_after_synthesis() -> None:
    fakes = Fakes()
    run(fakes)
    assert fakes.calls.index("recommend_fixes") == fakes.calls.index("synthesize_root_causes") + 1


def test_ambiguous_classification_takes_the_full_path() -> None:
    fakes = Fakes(classification=make_ambiguous())
    run(fakes)
    assert {"retrieve_knowledge", "recommend_fixes"} <= set(fakes.calls)


# --------------------------------------------------------------------------- OD-18 paths
@pytest.mark.parametrize(
    "outcome", [ClassificationOutcome.UNSUPPORTED, ClassificationOutcome.UNCLASSIFIED]
)
def test_unsupported_or_unclassified_skips_knowledge_and_fix(
    outcome: ClassificationOutcome,
) -> None:
    cls = make_failure_classification(
        outcome=outcome, category=None, support_level=SupportLevel.WEAK
    )
    fakes = Fakes(classification=cls)
    final = run(fakes)

    assert "analyze_logs" in fakes.calls
    assert "investigate_code" in fakes.calls
    assert "retrieve_knowledge" not in fakes.calls
    assert "recommend_fixes" not in fakes.calls
    assert fakes.calls[-4:] == [
        "synthesize_root_causes",
        "validate_evidence",
        "generate_report",
        "persist_investigation",
    ]
    assert fakes.calls.count("join_evidence") == 1
    assert "knowledge" not in final


def test_missing_classification_is_treated_as_unclassified() -> None:
    fakes = Fakes(classification=None)
    run(fakes)
    assert "investigate_code" in fakes.calls
    assert "retrieve_knowledge" not in fakes.calls
    assert "recommend_fixes" not in fakes.calls


# --------------------------------------------------------------------------- no logs / no jobs
def test_no_usable_logs_skips_agents_and_goes_to_synthesis() -> None:
    fakes = Fakes(processed={JOB_ID: make_processed_log(status="no_segments", segments=())})
    run(fakes)
    assert fakes.calls == [
        "validate_request",
        "fetch_run",
        "collect_jobs_and_logs",
        "preprocess_logs",
        "classify_failures",
        "synthesize_root_causes",
        "validate_evidence",
        "generate_report",
        "persist_investigation",
    ]


def test_no_jobs_goes_from_collection_to_synthesis() -> None:
    fakes = Fakes(jobs={})
    run(fakes)
    assert fakes.calls == [
        "validate_request",
        "fetch_run",
        "collect_jobs_and_logs",
        "synthesize_root_causes",
        "validate_evidence",
        "generate_report",
        "persist_investigation",
    ]


def test_job_collection_failure_gives_partial_report_not_finalize_error() -> None:
    """FR-15.7 and the design failure table: no ``finalize_error``, the failure is recorded."""
    fakes = Fakes()
    fakes.raises["collect_jobs_and_logs"] = RuntimeError("boom")
    final = run(fakes)
    assert "finalize_error" not in fakes.calls
    assert fakes.calls == [
        "validate_request",
        "fetch_run",
        "collect_jobs_and_logs",
        "synthesize_root_causes",
        "validate_evidence",
        "generate_report",
        "persist_investigation",
    ]
    assert "orchestration.node_unexpected_error" in {e.code for e in final["errors"]}
    failed = [s for s in final["step_records"] if s.status is AgentStatus.FAILED]
    assert [s.name for s in failed] == ["collect_jobs_and_logs"]
    assert partial_status(final) == (True, frozenset({"collect_jobs_and_logs"}))
    assert final["step_records"][-1].name == "persist_investigation"


# --------------------------------------------------------------------------- early failure
def test_invalid_request_goes_to_finalize_error() -> None:
    fakes = Fakes(valid=False)
    final = run(fakes)
    assert fakes.calls == ["validate_request", "finalize_error", "persist_investigation"]
    assert final["status"] is InvestigationStatus.FAILED
    assert len(final["errors"]) == 1


def test_run_not_found_goes_to_finalize_error() -> None:
    fakes = Fakes(run=None)
    final = run(fakes)
    assert fakes.calls == [
        "validate_request",
        "fetch_run",
        "finalize_error",
        "persist_investigation",
    ]
    assert final["status"] is InvestigationStatus.FAILED


def test_run_that_did_not_fail_goes_to_finalize_error() -> None:
    fakes = Fakes(run=make_workflow_run(conclusion="success"))
    run(fakes)
    assert fakes.calls == [
        "validate_request",
        "fetch_run",
        "finalize_error",
        "persist_investigation",
    ]


def test_fetch_run_exception_goes_to_finalize_error() -> None:
    fakes = Fakes()
    fakes.raises["fetch_run"] = NotFoundError("run not found")
    final = run(fakes)
    assert fakes.calls[-2:] == ["finalize_error", "persist_investigation"]
    assert [e.code for e in final["errors"]] == ["github.not_found"]


# --------------------------------------------------------------------------- failing nodes
def test_failing_branch_does_not_stop_the_other_branch_or_the_report() -> None:
    fakes = Fakes()
    fakes.raises["retrieve_knowledge"] = RuntimeError("boom")
    final = run(fakes)

    assert fakes.calls[-1] == "persist_investigation"
    assert "generate_report" in fakes.calls
    assert final["knowledge"][JOB_ID].status is AgentStatus.FAILED
    assert final["code_investigation"][JOB_ID].status is AgentStatus.OK
    assert [e.code for e in final["errors"]] == ["orchestration.node_unexpected_error"]
    failed = [s.name for s in final["step_records"] if s.status is AgentStatus.FAILED]
    assert failed == ["retrieve_knowledge"]


def test_failing_classification_continues_as_unclassified() -> None:
    fakes = Fakes()
    fakes.raises["classify_failures"] = RuntimeError("boom")
    run(fakes)
    assert "retrieve_knowledge" not in fakes.calls
    assert fakes.calls[-1] == "persist_investigation"


@pytest.mark.parametrize("name", [n for n in NODE_SPECS if n != "finalize_error"])
def test_no_exception_escapes_from_any_node(name: str) -> None:
    fakes = Fakes()
    fakes.raises[name] = RuntimeError("boom")
    final = run(fakes)
    assert final["step_records"]
    assert fakes.calls[-1] in {"persist_investigation", "finalize_error"}


# --------------------------------------------------------------------------- step budget
def test_step_budget_terminates_and_still_reports() -> None:
    fakes = Fakes()
    final = run(fakes, max_steps=8)

    assert final["step_count"] <= 8
    assert len(final["step_records"]) == final["step_count"]
    assert fakes.calls[-3:] == ["validate_evidence", "generate_report", "persist_investigation"]
    assert "orchestration.step_budget_exceeded" in {e.code for e in final["errors"]}
    executed = {s.name for s in final["step_records"]}
    assert executed >= {"generate_report", "persist_investigation"}
    assert len(fakes.calls) == final["step_count"]


@pytest.mark.parametrize("max_steps", [1, 2, 3, 4, 5, 20, 50])
def test_step_count_never_exceeds_max_steps(max_steps: int) -> None:
    fakes = Fakes()
    final = run(fakes, max_steps=max_steps)
    assert final["step_count"] <= max_steps


def test_recursion_limit_covers_the_longest_path() -> None:
    assert len(SUPPORTED_PATH) < RECURSION_LIMIT
    assert CLOSING_STEP_RESERVE == 3


# --------------------------------------------------------------------------- build errors
def test_build_graph_rejects_missing_and_unknown_nodes() -> None:
    nodes = Fakes().nodes()
    settings = load_settings(env_file=None)
    missing = dict(nodes)
    del missing["fetch_run"]
    with pytest.raises(ValueError, match="missing=\\['fetch_run'\\]"):
        build_graph(missing, settings)
    with pytest.raises(ValueError, match="unknown=\\['extra'\\]"):
        build_graph({**nodes, "extra": nodes["fetch_run"]}, settings)


def test_routing_module_names_match_node_specs() -> None:
    names = {v for k, v in vars(r).items() if k.isupper() and isinstance(v, str)}
    assert names == set(NODE_SPECS)


@pytest.mark.parametrize("max_steps", [8, 9, 10, 11, 12])
def test_parallel_branches_never_consume_the_closing_reserve(max_steps: int) -> None:
    fakes = Fakes()
    final = run(fakes, max_steps=max_steps)
    assert final["step_count"] <= max_steps
    assert len(final["step_records"]) == final["step_count"] == len(fakes.calls)
    assert fakes.calls[-3:] == ["validate_evidence", "generate_report", "persist_investigation"]
    if max_steps == 10:  # one regular slot left at the parallel superstep
        assert "investigate_code" in fakes.calls
        assert "retrieve_knowledge" not in fakes.calls
        assert "knowledge" in final
        assert final["knowledge"][JOB_ID].status is AgentStatus.FAILED
    if max_steps >= 12:  # room for both branches and synthesis
        assert {"investigate_code", "retrieve_knowledge"} <= set(fakes.calls)
