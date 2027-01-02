"""Investigation state: JSON round trip, reducers and disjoint branch keys (task 23.1)."""

from __future__ import annotations

from functools import reduce
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from langgraph.graph import END, START, StateGraph
from pydantic import TypeAdapter

from buildsage.common.errors import EvidenceValidationError
from buildsage.contracts.enums import AgentStatus, InvestigationStatus
from buildsage.contracts.evidence import EvidenceItem
from buildsage.contracts.observability import ErrorInfo, StepRecord
from buildsage.contracts.report import InvestigationRequest
from buildsage.contracts.testing.factories import (
    JOB_ID,
    NOW,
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
    make_processed_log,
    make_workflow_run,
)
from buildsage.orchestration.state import (
    CODE_BRANCH_KEYS,
    KNOWLEDGE_BRANCH_KEYS,
    REDUCER_KEYS,
    InvestigationState,
    append_errors,
    append_step_records,
    initial_state,
    merge_evidence,
    sum_steps,
    to_contract_state,
)

ITEMS = (log_evidence_item(), code_evidence_item(), knowledge_evidence_item())
REQUEST = InvestigationRequest(repository=REPOSITORY, run_id=RUN_ID)


def _map(items: tuple[EvidenceItem, ...]) -> dict[str, EvidenceItem]:
    return {i.evidence_id: i for i in items}


def _step(name: str, duration: int = 1) -> StepRecord:
    return StepRecord(name=name, status=AgentStatus.OK, started_at=NOW, duration_ms=duration)


def _error(code: str) -> ErrorInfo:
    return ErrorInfo(code=code, message="m", component="c", retryable=False)


# --------------------------------------------------------------------------- round trip


def _full_state() -> InvestigationState:
    state = initial_state("inv-1", REQUEST)
    state.update(
        run=make_workflow_run(),
        jobs={JOB_ID: make_failed_job()},
        processed={JOB_ID: make_processed_log()},
        classifications={JOB_ID: make_failure_classification()},
        code_investigation={
            JOB_ID: make_agent_output("code_investigation", make_code_investigation_output())
        },
        knowledge={
            JOB_ID: make_agent_output("knowledge_retrieval", make_knowledge_retrieval_output())
        },
        evidence=_map(ITEMS),
        step_records=(_step("fetch_run"),),
        errors=(_error("x.y"),),
        step_count=1,
        status=InvestigationStatus.RUNNING,
    )
    return state


def test_state_round_trips_through_json() -> None:
    adapter = TypeAdapter(InvestigationState)
    state = _full_state()
    restored = adapter.validate_json(adapter.dump_json(state))
    assert restored == state


def test_state_converts_to_the_contract_model() -> None:
    contract = to_contract_state(_full_state())
    assert contract.investigation_id == "inv-1"
    assert set(contract.evidence) == {i.evidence_id for i in ITEMS}


def test_initial_state_is_queued_with_empty_reducer_keys() -> None:
    state = initial_state("inv-1", REQUEST)
    assert state["status"] is InvestigationStatus.QUEUED
    assert state["evidence"] == {}
    assert state["step_records"] == ()
    assert state["errors"] == ()
    assert state["step_count"] == 0


# --------------------------------------------------------------------------- reducers


subsets = st.lists(st.sampled_from(ITEMS), max_size=6).map(lambda xs: _map(tuple(xs)))


@given(a=subsets, b=subsets, c=subsets)
def test_merge_evidence_is_associative_commutative_with_identity(
    a: dict[str, EvidenceItem], b: dict[str, EvidenceItem], c: dict[str, EvidenceItem]
) -> None:
    assert merge_evidence(merge_evidence(a, b), c) == merge_evidence(a, merge_evidence(b, c))
    assert merge_evidence(a, b) == merge_evidence(b, a)
    assert merge_evidence(a, None) == merge_evidence(None, a) == merge_evidence(a, {})
    assert merge_evidence(a, a) == merge_evidence(a, {})


def test_merge_evidence_unions_disjoint_and_is_sorted() -> None:
    merged = merge_evidence(_map(ITEMS[:1]), _map(ITEMS[1:]))
    assert list(merged) == sorted(i.evidence_id for i in ITEMS)


def test_merge_evidence_rejects_conflicting_content() -> None:
    original = ITEMS[0]
    conflicting = original.model_copy(update={"content_hash": "0" * 64})
    with pytest.raises(EvidenceValidationError):
        merge_evidence(_map((original,)), _map((conflicting,)))


def test_merge_evidence_rejects_a_key_that_is_not_the_item_id() -> None:
    with pytest.raises(EvidenceValidationError):
        merge_evidence({"wrong": ITEMS[0]}, {})


@given(
    a=st.lists(st.sampled_from("abc")),
    b=st.lists(st.sampled_from("abc")),
    c=st.lists(st.sampled_from("abc")),
)
def test_append_reducers_are_associative_with_identity(
    a: list[str], b: list[str], c: list[str]
) -> None:
    sa, sb, sc = (tuple(_step(n) for n in xs) for xs in (a, b, c))
    assert append_step_records(append_step_records(sa, sb), sc) == append_step_records(
        sa, append_step_records(sb, sc)
    )
    assert append_step_records(sa, None) == sa == append_step_records((), sa)
    ea, eb = (tuple(_error(f"e.{n}") for n in xs) for xs in (a, b))
    assert append_errors(ea, eb) == ea + eb
    assert append_errors(None, ea) == ea


def test_append_keeps_order() -> None:
    merged = append_step_records((_step("a"),), (_step("b"), _step("c")))
    assert [s.name for s in merged] == ["a", "b", "c"]


@given(xs=st.lists(st.integers(min_value=0, max_value=50)))
def test_sum_steps_is_a_sum_with_identity_zero(xs: list[int]) -> None:
    assert reduce(sum_steps, xs, 0) == sum(xs)
    assert sum_steps(None, 3) == 3 == sum_steps(3, 0)


def test_sum_steps_rejects_negative() -> None:
    with pytest.raises(ValueError, match="negative"):
        sum_steps(1, -2)


# --------------------------------------------------------------------------- branch keys


def test_branch_keys_are_disjoint_and_exist_in_the_state() -> None:
    keys = set(InvestigationState.__annotations__)
    assert CODE_BRANCH_KEYS.isdisjoint(KNOWLEDGE_BRANCH_KEYS)
    assert keys >= (CODE_BRANCH_KEYS | KNOWLEDGE_BRANCH_KEYS | REDUCER_KEYS)
    assert set(InvestigationState.__annotations__) >= REDUCER_KEYS


def _run_parallel(code_keys: dict[str, Any], knowledge_keys: dict[str, Any]) -> dict[str, Any]:
    graph = StateGraph(InvestigationState)
    graph.add_node("start", lambda _s: {"step_count": 1})
    graph.add_node("code", lambda _s: code_keys)
    graph.add_node("knowledge", lambda _s: knowledge_keys)
    graph.add_node("join", lambda _s: {"step_count": 1})
    graph.add_edge(START, "start")
    graph.add_edge("start", "code")
    graph.add_edge("start", "knowledge")
    graph.add_edge(["code", "knowledge"], "join")
    graph.add_edge("join", END)
    return dict(graph.compile().invoke(initial_state("inv-1", REQUEST)))


def test_langgraph_applies_the_reducers_to_parallel_branches() -> None:
    code_out = make_agent_output("code_investigation", make_code_investigation_output())
    kn_out = make_agent_output("knowledge_retrieval", make_knowledge_retrieval_output())
    result = _run_parallel(
        {
            "code_investigation": {JOB_ID: code_out},
            "evidence": _map(ITEMS[:2]),
            "step_records": (_step("investigate_code"),),
            "step_count": 1,
        },
        {
            "knowledge": {JOB_ID: kn_out},
            "evidence": _map(ITEMS[1:]),
            "step_records": (_step("retrieve_knowledge"),),
            "step_count": 1,
        },
    )
    assert result["code_investigation"] == {JOB_ID: code_out}
    assert result["knowledge"] == {JOB_ID: kn_out}
    assert set(result["evidence"]) == {i.evidence_id for i in ITEMS}
    assert {s.name for s in result["step_records"]} == {"investigate_code", "retrieve_knowledge"}
    assert result["step_count"] == 4


def test_langgraph_rejects_two_parallel_writers_of_a_replace_key() -> None:
    with pytest.raises(Exception, match=r"(?i)at key|InvalidUpdate|can receive only one value"):
        _run_parallel(
            {"status": InvestigationStatus.RUNNING}, {"status": InvestigationStatus.RUNNING}
        )
