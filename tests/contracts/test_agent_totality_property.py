"""Property 17: agent output totality (task 18.1).

**Validates: Requirements 11.1, 14.1, 25.4, 30.6**

For any scripted LLM behaviour and any input variation, every registered agent returns a
schema-valid ``AgentOutput`` and never raises. ``failed`` always carries an ``ErrorInfo``.

Agents register from their owner's test folder (``tests/**/agent_registration.py``), see
``tests/contracts/agent_registry.py``. The property runs once per registered agent.
"""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import HealthCheck, event, given, settings

from buildsage.contracts.agents import AgentOutput
from buildsage.contracts.enums import AgentStatus
from buildsage.contracts.observability import ErrorInfo
from tests.contracts import agent_registry as registry
from tests.contracts.agent_behaviours import BehaviourLLM, Step, StepKind, scenarios, scripts

MAX_EXAMPLES = 100

AGENTS = sorted(registry.registered())


def _cited_ids(value: Any) -> set[str]:
    """Every ``evidence_id`` and ``evidence_ids`` entry anywhere in a dumped payload."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "evidence_id" and isinstance(item, str):
                found.add(item)
            elif key == "evidence_ids" and isinstance(item, (list, tuple)):
                found.update(i for i in item if isinstance(i, str))
            else:
                found |= _cited_ids(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found |= _cited_ids(item)
    return found


def _llm_findings(out: AgentOutput[Any]) -> int:
    findings = getattr(out.payload, "findings", ())
    return sum(1 for f in findings if str(f.produced_by).endswith(".llm"))


def assert_total(out: object, name: str, allowed: frozenset[str]) -> None:
    """The Property 17 assertions on one output."""
    assert isinstance(out, AgentOutput)
    assert out.agent == name
    assert isinstance(out.status, AgentStatus)
    assert out.status in set(AgentStatus)
    again = type(out).model_validate_json(out.model_dump_json())
    assert again == out
    assert type(out).model_validate(out.model_dump(mode="json")) == out
    if out.status is AgentStatus.FAILED:
        assert isinstance(out.error, ErrorInfo)
        assert out.payload is None
    else:
        assert out.payload is not None
    if out.payload is not None:
        cited = _cited_ids(out.payload.model_dump(mode="json"))
        assert cited <= allowed, sorted(cited - allowed)


@pytest.mark.parametrize("name", AGENTS)
@settings(
    max_examples=MAX_EXAMPLES,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(script=scripts(), scenario=scenarios())
def test_agent_output_is_total(
    name: str, script: tuple[Step, ...], scenario: registry.Scenario
) -> None:
    llm = BehaviourLLM(script)
    case = registry.registered()[name](llm=llm, scenario=scenario)
    run = case.execute()  # must not raise
    assert_total(run.output, name, run.allowed_evidence_ids)
    event(f"status={run.output.status.value}")
    event(f"llm_findings={_llm_findings(run.output) > 0}")


@pytest.mark.parametrize("name", AGENTS)
def test_llm_failures_never_make_the_agent_raise(name: str) -> None:
    """Every failing step kind, on the default scenario, gives a total output."""
    failing = [
        k for k in StepKind if k not in {StepKind.VALID, StepKind.EMPTY, StepKind.UNKNOWN_IDS}
    ]
    for kind in failing:
        llm = BehaviourLLM((Step(kind),))
        run = registry.registered()[name](llm=llm, scenario=registry.Scenario()).execute()
        assert_total(run.output, name, run.allowed_evidence_ids)


@pytest.mark.parametrize("name", AGENTS)
@pytest.mark.parametrize("mode", ["ok", "no_results", "error_response", "raises", "index_fails"])
@pytest.mark.parametrize(
    "classification", ["classified", "ambiguous", "unsupported", "unclassified"]
)
def test_input_variations_never_make_the_agent_raise(
    name: str, mode: registry.RetrievalMode, classification: registry.ClassificationKind
) -> None:
    """Every retrieval fault and classification outcome, with a useful LLM answer."""
    scenario = registry.Scenario(retrieval=mode, classification=classification)
    llm = BehaviourLLM((Step(StepKind.VALID),))
    run = registry.registered()[name](llm=llm, scenario=scenario).execute()
    assert_total(run.output, name, run.allowed_evidence_ids)


def test_all_four_agents_are_registered() -> None:
    assert set(registry.registered()) == set(registry.AGENT_NAMES)


def test_developer_a_agents_are_registered() -> None:
    assert {"log_analysis", "code_investigation"} <= set(registry.registered())
