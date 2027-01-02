"""Property 26: branch isolation (design; FR-15.8, FR-25.8; task 23.5).

For any investigation input and any failure injected into exactly one of ``investigate_code`` and
``retrieve_knowledge``, the other branch's output (its disjoint state key and its evidence
contributions) equals its output in a run without failures. The failing branch's failure is
recorded and the graph still completes.

The fake branch nodes are deterministic functions of their declared read slice. Failures are raised
or returned immediately, so no test waits for a real timeout.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel

from buildsage.common.errors import NotFoundError
from buildsage.common.settings import load_settings
from buildsage.contracts.agents import AgentOutput
from buildsage.contracts.enums import (
    AgentStatus,
    ClassificationOutcome,
    FailureCategory,
    InvestigationStatus,
    SupportLevel,
)
from buildsage.contracts.evidence import CodeRef, EvidenceItem, KnowledgeRef
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import CategoryCandidate, FailureClassification
from buildsage.contracts.report import InvestigationRequest
from buildsage.contracts.testing.factories import (
    COMMIT_SHA,
    INVESTIGATION_ID,
    REPOSITORY,
    RUN_ID,
    make_agent_output,
    make_code_investigation_output,
    make_failed_job,
    make_failure_classification,
    make_knowledge_retrieval_output,
    make_log_segment,
    make_processed_log,
    make_synthesis_output,
    make_workflow_run,
)
from buildsage.orchestration import routing as r
from buildsage.orchestration.graph import NODE_SPECS, build_graph, run_investigation
from buildsage.orchestration.state import InvestigationState, initial_state
from buildsage.orchestration.wrapper import NodeFn, NodeTimeoutError

CODE: Final = r.INVESTIGATE_CODE
KNOWLEDGE: Final = r.RETRIEVE_KNOWLEDGE
_KEY: Final = {CODE: "code_investigation", KNOWLEDGE: "knowledge"}
_REGISTERED_BY: Final = {CODE: "code_retrieval", KNOWLEDGE: "knowledge_retrieval"}
_MODES: Final = ("raise", "buildsage_error", "timeout_error", "failed_output", "degraded_output")
_SUPPORTED: Final = (ClassificationOutcome.CLASSIFIED, ClassificationOutcome.AMBIGUOUS)
_OTHER: Final = (ClassificationOutcome.UNSUPPORTED, ClassificationOutcome.UNCLASSIFIED)


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class Scenario:
    job_ids: tuple[int, ...]
    outcomes: tuple[ClassificationOutcome, ...]  # one per job, at least one supported
    evidence_lines: tuple[int, ...]  # pre-branch evidence, written by preprocess_logs


@st.composite
def scenarios(draw: st.DrawFn) -> Scenario:
    job_ids = tuple(draw(st.lists(st.integers(1, 10**6), min_size=1, max_size=3, unique=True)))
    first = draw(st.sampled_from(_SUPPORTED))  # both branches run only with a supported job
    rest = draw(
        st.lists(
            st.sampled_from(_SUPPORTED + _OTHER),
            min_size=len(job_ids) - 1,
            max_size=len(job_ids) - 1,
        )
    )
    lines = draw(st.lists(st.integers(1, 500), max_size=3, unique=True))
    return Scenario(job_ids, (first, *rest), tuple(lines))


@dataclass(frozen=True, slots=True)
class Failure:
    branch: str
    mode: str


failures = st.builds(Failure, st.sampled_from((CODE, KNOWLEDGE)), st.sampled_from(_MODES))


# --------------------------------------------------------------------------- fake graph


def _classification(job_id: int, outcome: ClassificationOutcome) -> FailureClassification:
    segment_id = make_log_segment(job_id=job_id).segment_id
    if outcome is ClassificationOutcome.CLASSIFIED:
        return make_failure_classification(job_id=job_id, evidence_ids=(segment_id,))
    if outcome is ClassificationOutcome.AMBIGUOUS:
        candidates = tuple(
            CategoryCandidate(category=c, evidence_ids=(segment_id,))
            for c in (FailureCategory.UNIT_TEST, FailureCategory.CONFIG_ENV)
        )
        return make_failure_classification(
            job_id=job_id,
            outcome=outcome,
            category=None,
            candidates=candidates,
            evidence_ids=(segment_id,),
        )
    return make_failure_classification(
        job_id=job_id,
        outcome=outcome,
        category=None,
        support_level=SupportLevel.WEAK,
        evidence_ids=(segment_id,),
    )


def _digest(branch: str, state: InvestigationState) -> str:
    """Deterministic fingerprint of the slice a branch reads."""
    cls = {
        j: (c.outcome.value, c.category.value if c.category else None)
        for j, c in sorted(state.get("classifications", {}).items())
    }
    parts = (
        branch,
        sorted(state.get("jobs", {})),
        cls,
        sorted(state.get("evidence", {})),
        sorted(state.get("log_analysis", {})),
    )
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def _failed_output(agent: str) -> AgentOutput[BaseModel]:
    error = ErrorInfo(
        code="test.injected", message="injected failure", component="test", retryable=False
    )
    return AgentOutput[BaseModel](agent=agent, status=AgentStatus.FAILED, error=error)


def _branch_node(branch: str, failure: Failure | None) -> NodeFn:
    injected = failure if failure is not None and failure.branch == branch else None

    def fn(state: InvestigationState) -> Mapping[str, Any]:
        if injected is not None:
            if injected.mode == "raise":
                raise RuntimeError("injected")
            if injected.mode == "buildsage_error":
                raise NotFoundError("injected")
            if injected.mode == "timeout_error":
                raise NodeTimeoutError("injected timeout-like error")
        digest = _digest(branch, state)
        number = int(digest[:6], 16) + 1
        payload = (
            make_code_investigation_output()
            if branch == CODE
            else make_knowledge_retrieval_output()
        )
        outputs: dict[int, Any] = {}
        for job_id in sorted(state.get("jobs", {})):
            status = AgentStatus.OK
            if injected is not None and injected.mode == "degraded_output":
                status = AgentStatus.DEGRADED
            if injected is not None and injected.mode == "failed_output":
                outputs[job_id] = _failed_output(branch)
                continue
            outputs[job_id] = make_agent_output(branch, payload, status=status).model_copy(
                update={"limitations": (f"{digest}:{job_id}",)}
            )
        evidence: dict[str, EvidenceItem] = {}
        if injected is None or injected.mode == "degraded_output":
            ref: CodeRef | KnowledgeRef = (
                CodeRef(
                    repository=REPOSITORY.full_name,
                    commit_sha=COMMIT_SHA,
                    path=f"src/{digest[:8]}.java",
                    start_line=number,
                    end_line=number + 1,
                )
                if branch == CODE
                else KnowledgeRef(doc_id=f"kb-{digest[:8]}", section="s", version="1")
            )
            item = EvidenceItem.create(
                reference=ref, content=digest, registered_by=_REGISTERED_BY[branch], relevance=0.5
            )
            evidence[item.evidence_id] = item
        return {_KEY[branch]: outputs, "evidence": evidence}

    return fn


def _nodes(scenario: Scenario, failure: Failure | None) -> dict[str, NodeFn]:
    jobs = {j: make_failed_job(job_id=j) for j in scenario.job_ids}
    processed = {
        j: make_processed_log(job_id=j, segments=(make_log_segment(job_id=j),))
        for j in scenario.job_ids
    }
    classifications = {
        j: _classification(j, o) for j, o in zip(scenario.job_ids, scenario.outcomes, strict=True)
    }
    pre_evidence: dict[str, EvidenceItem] = {}
    for line in scenario.evidence_lines:
        ref = CodeRef(
            repository=REPOSITORY.full_name,
            commit_sha=COMMIT_SHA,
            path="src/Pre.java",
            start_line=line,
            end_line=line,
        )
        item = EvidenceItem.create(
            reference=ref, content=f"pre {line}", registered_by="preprocess", relevance=0.1
        )
        pre_evidence[item.evidence_id] = item

    def const(update: Mapping[str, Any]) -> NodeFn:
        return lambda _state: update

    nodes: dict[str, NodeFn] = {name: const({}) for name in NODE_SPECS}
    nodes[r.VALIDATE_REQUEST] = const({"status": InvestigationStatus.RUNNING})
    nodes[r.FETCH_RUN] = const({"run": make_workflow_run()})
    nodes[r.COLLECT_JOBS_AND_LOGS] = const({"jobs": jobs, "evidence": {}})
    nodes[r.PREPROCESS_LOGS] = const({"processed": processed, "evidence": pre_evidence})
    nodes[r.CLASSIFY_FAILURES] = const({"classifications": classifications})
    nodes[r.ANALYZE_LOGS] = const({"log_analysis": {}})
    nodes[r.SYNTHESIZE_ROOT_CAUSES] = const({"synthesis": make_synthesis_output()})
    nodes[r.GENERATE_REPORT] = const({"status": InvestigationStatus.COMPLETED})
    nodes[CODE] = _branch_node(CODE, failure)
    nodes[KNOWLEDGE] = _branch_node(KNOWLEDGE, failure)
    return nodes


def _run(scenario: Scenario, failure: Failure | None) -> InvestigationState:
    graph = build_graph(_nodes(scenario, failure), load_settings(env_file=None))
    request = InvestigationRequest(repository=REPOSITORY, run_id=RUN_ID)
    return run_investigation(graph, initial_state(INVESTIGATION_ID, request))


def _contributions(state: InvestigationState, branch: str) -> dict[str, EvidenceItem]:
    return {
        k: v
        for k, v in state.get("evidence", {}).items()
        if v.registered_by == _REGISTERED_BY[branch]
    }


# --------------------------------------------------------------------------- property


@given(scenario=scenarios(), failure=failures)
def test_property_26_branch_isolation(scenario: Scenario, failure: Failure) -> None:
    """**Validates: Requirements 15.8, 25.8**"""
    healthy = KNOWLEDGE if failure.branch == CODE else CODE
    baseline = _run(scenario, None)
    faulty = _run(scenario, failure)

    # Both runs complete, including the closing nodes.
    for final in (baseline, faulty):
        assert final["status"] is InvestigationStatus.COMPLETED
        assert final["step_records"][-1].name == r.PERSIST_INVESTIGATION
    assert not baseline.get("errors")

    # The healthy branch is unaffected: same output and same evidence contributions.
    assert baseline[_KEY[healthy]]  # type: ignore[literal-required]
    assert faulty[_KEY[healthy]] == baseline[_KEY[healthy]]  # type: ignore[literal-required]
    assert _contributions(faulty, healthy) == _contributions(baseline, healthy)
    assert _contributions(faulty, healthy)
    assert {s.name: s.status for s in faulty["step_records"]}[healthy] is AgentStatus.OK

    # Evidence written before the branches is untouched.
    pre = {k: v for k, v in baseline["evidence"].items() if v.registered_by == "preprocess"}
    assert {k: v for k, v in faulty["evidence"].items() if v.registered_by == "preprocess"} == pre

    # The failing branch's failure is recorded.
    outputs = faulty[_KEY[failure.branch]]  # type: ignore[literal-required]
    assert set(outputs) == set(scenario.job_ids)
    step = {s.name: s.status for s in faulty["step_records"]}[failure.branch]
    if failure.mode == "degraded_output":
        assert {o.status for o in outputs.values()} == {AgentStatus.DEGRADED}
        assert step is AgentStatus.DEGRADED
    else:
        assert {o.status for o in outputs.values()} == {AgentStatus.FAILED}
        assert all(o.error is not None for o in outputs.values())
        assert step is AgentStatus.FAILED
        assert not _contributions(faulty, failure.branch)
    if failure.mode in ("raise", "buildsage_error", "timeout_error"):
        assert len(faulty["errors"]) == 1
        expected = {
            "raise": "orchestration.node_unexpected_error",
            "buildsage_error": NotFoundError.default_code,
            "timeout_error": "orchestration.node_timeout",
        }[failure.mode]
        assert faulty["errors"][0].code == expected
    else:
        assert not faulty.get("errors")
