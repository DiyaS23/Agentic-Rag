"""Node wrapper: budget, slices, error conversion, timeout, step records (task 23.2)."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from datetime import timedelta
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from buildsage.common.errors import GitHubTimeoutError, LLMUnavailableError
from buildsage.common.settings import load_settings
from buildsage.contracts.enums import AgentStatus
from buildsage.contracts.testing.factories import (
    JOB_ID,
    NOW,
    log_evidence_item,
    make_code_investigation_output,
    make_failed_job,
)
from buildsage.orchestration.state import InvestigationState
from buildsage.orchestration.wrapper import NodeWrapper

SECRET = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


class FakeClock:
    """Advances by ``step`` seconds on every ``monotonic`` call."""

    def __init__(self, step: float = 0.25) -> None:
        self.t = 100.0
        self.step = step

    def monotonic(self) -> float:
        value = self.t
        self.t += self.step
        return value


def make_wrapper(**settings: Any) -> NodeWrapper:
    clock = FakeClock()
    return NodeWrapper(
        load_settings(env_file=None, **settings), now=lambda: NOW, monotonic=clock.monotonic
    )


def base_state(**extra: Any) -> InvestigationState:
    return InvestigationState(step_count=0, jobs={JOB_ID: make_failed_job()}, **extra)  # type: ignore[typeddict-item]


def test_success_returns_declared_writes_and_bookkeeping() -> None:
    wrap = make_wrapper()

    @wrap.node("collect", reads={"jobs"}, writes={"evidence"})
    def node(state: InvestigationState) -> Mapping[str, Any]:
        item = log_evidence_item()
        return {"evidence": {item.evidence_id: item}}

    out = node(base_state())
    assert set(out["evidence"]) == {log_evidence_item().evidence_id}
    assert out["step_count"] == 1
    assert "errors" not in out
    (record,) = out["step_records"]
    assert (record.name, record.status, record.job_ids) == ("collect", AgentStatus.OK, (JOB_ID,))


def test_node_only_sees_declared_reads() -> None:
    wrap = make_wrapper()
    seen: list[set[str]] = []

    @wrap.node("n", reads={"jobs"}, writes=set())
    def node(state: InvestigationState) -> Mapping[str, Any]:
        seen.append(set(state))
        return {}

    node(base_state(investigation_id="x"))
    assert seen == [{"jobs"}]


def test_build_sage_error_keeps_code_and_message() -> None:
    wrap = make_wrapper()

    @wrap.node("fetch", reads=set(), writes=set())
    def node(state: InvestigationState) -> Mapping[str, Any]:
        raise GitHubTimeoutError("GitHub timed out")

    out = node(base_state())
    (err,) = out["errors"]
    assert (err.code, err.message, err.component) == (
        "github.timeout",
        "GitHub timed out",
        "github",
    )
    assert out["step_records"][0].status is AgentStatus.FAILED
    assert out["step_count"] == 1


def test_arbitrary_exception_becomes_generic_error_without_its_text() -> None:
    wrap = make_wrapper()

    @wrap.node("n", reads=set(), writes=set())
    def node(state: InvestigationState) -> Mapping[str, Any]:
        raise RuntimeError(f"boom with {SECRET}")

    (err,) = node(base_state())["errors"]
    assert err.code == "orchestration.node_unexpected_error"
    assert "RuntimeError" in err.message
    assert SECRET not in err.message


def test_build_sage_error_message_is_redacted() -> None:
    wrap = make_wrapper()

    @wrap.node("n", reads=set(), writes=set())
    def node(state: InvestigationState) -> Mapping[str, Any]:
        raise LLMUnavailableError(f"cannot reach model, token={SECRET}")

    (err,) = node(base_state())["errors"]
    assert SECRET not in err.message


def test_agent_node_failure_writes_failed_output_per_job() -> None:
    wrap = make_wrapper()

    @wrap.node(
        "investigate_code",
        reads={"jobs"},
        writes={"code_investigation"},
        agent_output_key="code_investigation",
        agent="code_investigation",
    )
    def node(state: InvestigationState) -> Mapping[str, Any]:
        raise LLMUnavailableError("ollama down")

    out = node(base_state())
    (err,) = out["errors"]
    output = out["code_investigation"][JOB_ID]
    assert output.status is AgentStatus.FAILED
    assert output.agent == "code_investigation"
    assert output.error == err
    assert output.payload is None


def test_agent_step_status_reflects_degraded_output() -> None:
    wrap = make_wrapper()
    payload = make_code_investigation_output()

    @wrap.node(
        "n", reads={"jobs"}, writes={"code_investigation"}, agent_output_key="code_investigation"
    )
    def node(state: InvestigationState) -> Mapping[str, Any]:
        from buildsage.contracts.testing.factories import make_agent_output

        return {
            "code_investigation": {
                JOB_ID: make_agent_output("c", payload, status=AgentStatus.DEGRADED)
            }
        }

    assert node(base_state())["step_records"][0].status is AgentStatus.DEGRADED


def test_budget_exceeded_does_not_run_node() -> None:
    wrap = make_wrapper(max_steps=2)
    calls: list[int] = []

    @wrap.node(
        "n", reads=set(), writes={"code_investigation"}, agent_output_key="code_investigation"
    )
    def node(state: InvestigationState) -> Mapping[str, Any]:
        calls.append(1)
        return {}

    out = node(InvestigationState(step_count=2, jobs={JOB_ID: make_failed_job()}))
    assert calls == []
    assert out["errors"][0].code == "orchestration.step_budget_exceeded"
    assert out["code_investigation"][JOB_ID].status is AgentStatus.FAILED
    assert "step_count" not in out
    assert "step_records" not in out


def test_budget_allows_up_to_max_steps() -> None:
    wrap = make_wrapper(max_steps=2)

    @wrap.node("n", reads=set(), writes=set())
    def node(state: InvestigationState) -> Mapping[str, Any]:
        return {}

    assert node(InvestigationState(step_count=1))["step_count"] == 1


def test_timeout_yields_error_and_discards_late_result() -> None:
    wrap = make_wrapper(node_timeout_s=0.05)
    release = threading.Event()
    finished = threading.Event()

    @wrap.node("slow", reads=set(), writes={"evidence"})
    def node(state: InvestigationState) -> Mapping[str, Any]:
        release.wait(10)
        finished.set()
        item = log_evidence_item()
        return {"evidence": {item.evidence_id: item}}

    out = node(base_state())
    assert out["errors"][0].code == "orchestration.node_timeout"
    assert "evidence" not in out
    assert out["step_records"][0].status is AgentStatus.FAILED
    release.set()
    assert finished.wait(5)


def test_undeclared_write_is_rejected_and_discarded() -> None:
    wrap = make_wrapper()

    @wrap.node("n", reads=set(), writes={"evidence"})
    def node(state: InvestigationState) -> Mapping[str, Any]:
        return {"evidence": {}, "report": "x"}

    out = node(base_state())
    assert out["errors"][0].code == "orchestration.undeclared_write"
    assert "report" in out["errors"][0].message
    assert "evidence" not in out
    assert out["step_records"][0].status is AgentStatus.FAILED


def test_non_mapping_result_is_an_error() -> None:
    wrap = make_wrapper()

    @wrap.node("n", reads=set(), writes=set())
    def node(state: InvestigationState) -> Mapping[str, Any]:
        return None  # type: ignore[return-value]

    assert node(base_state())["errors"][0].code == "orchestration.invalid_node_result"


def test_conflicting_evidence_is_caught_in_wrapper() -> None:
    wrap = make_wrapper()

    @wrap.node("n", reads=set(), writes={"evidence"})
    def node(state: InvestigationState) -> Mapping[str, Any]:
        return {"evidence": {"wrong-key": log_evidence_item()}}

    assert node(base_state())["errors"][0].code == "validation.evidence_key_mismatch"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reads": {"nope"}, "writes": set()},
        {"reads": set(), "writes": {"step_count"}},
        {"reads": set(), "writes": {"evidence"}, "agent_output_key": "knowledge"},
    ],
)
def test_bad_declarations_fail_at_build_time(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        make_wrapper().node("n", **kwargs)


def test_step_record_fields_with_fake_clock() -> None:
    wrap = make_wrapper()

    @wrap.node("analyze_logs", reads=set(), writes=set())
    def node(state: InvestigationState) -> Mapping[str, Any]:
        return {}

    (record,) = node(base_state())["step_records"]
    assert record.started_at == NOW
    assert record.duration_ms == 250  # FakeClock advances 0.25 s between the two reads
    assert record.started_at + timedelta(0) == NOW


@given(
    message=st.text(max_size=300),
    exc_type=st.sampled_from([ValueError, RuntimeError, KeyError, OSError, ZeroDivisionError]),
    is_agent=st.booleans(),
)
def test_no_exception_escapes_any_wrapped_node(
    message: str, exc_type: type[Exception], is_agent: bool
) -> None:
    wrap = make_wrapper()

    @wrap.node(
        "n",
        reads=set(),
        writes={"knowledge"},
        agent_output_key="knowledge" if is_agent else None,
    )
    def node(state: InvestigationState) -> Mapping[str, Any]:
        raise exc_type(message + SECRET)

    out = node(base_state())
    assert out["step_count"] == 1
    assert len(out["step_records"]) == 1
    (err,) = out["errors"]
    assert SECRET not in err.message
    if is_agent:
        assert out["knowledge"][JOB_ID].error == err
