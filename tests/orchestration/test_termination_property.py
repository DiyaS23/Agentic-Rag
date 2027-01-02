"""Property 27: bounded termination with step records (task 23.6).

**Validates: Requirements 15.9, 15.10, 24.1, 29.5**

Runs the real graph with fake nodes under generated failure, retry and budget combinations.
Retries are node-internal, so a fake that "retries" loops inside one call and still counts as one
executed node.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from buildsage.common.errors import BuildSageError
from buildsage.common.settings import load_settings
from buildsage.contracts.enums import AgentStatus, ClassificationOutcome
from buildsage.contracts.report import InvestigationRequest
from buildsage.contracts.testing.factories import (
    INVESTIGATION_ID,
    JOB_ID,
    REPOSITORY,
    RUN_ID,
    make_agent_output,
    make_failure_classification,
    make_log_analysis_output,
    make_processed_log,
    make_workflow_run,
)
from buildsage.orchestration import routing as r
from buildsage.orchestration.graph import (
    CLOSING_STEP_RESERVE,
    NODE_SPECS,
    build_graph,
    run_investigation,
)
from buildsage.orchestration.state import InvestigationState, initial_state
from buildsage.orchestration.wrapper import NodeFn
from tests.orchestration.test_graph import Fakes

_NODES = tuple(NODE_SPECS)
_PATHS = ("supported", "unsupported", "no_logs", "early_failure")
_SIMPLE = ("ok", "degraded", "raise", "retryable", "non_retryable")


@dataclass(frozen=True, slots=True)
class Behaviour:
    kind: str  # one of _SIMPLE, "retry_ok" or "retry_fail"
    retries: int = 0


behaviours = st.one_of(
    st.sampled_from(_SIMPLE).map(Behaviour),
    st.builds(Behaviour, st.sampled_from(("retry_ok", "retry_fail")), st.integers(1, 4)),
)

scenarios = st.fixed_dictionaries(
    {
        "max_steps": st.integers(1, 60),
        "path": st.sampled_from(_PATHS),
        "plan": st.dictionaries(st.sampled_from(_NODES), behaviours, max_size=len(_NODES)),
    }
)


class ScriptedFakes(Fakes):
    """Fakes whose nodes follow a scripted behaviour and track every execution."""

    def __init__(self, plan: Mapping[str, Behaviour], **scenario: Any) -> None:
        super().__init__(**scenario)
        self.plan = plan
        self.attempts: Counter[str] = Counter()  # node-internal retry attempts

    def _make(self, name: str) -> NodeFn:
        behave = getattr(self, f"_{name}")
        plan = self.plan.get(name, Behaviour("ok"))

        def fn(state: InvestigationState) -> Mapping[str, Any]:
            self._record(name, state)  # one call == one executed node
            if plan.kind == "raise":
                raise RuntimeError("boom")
            if plan.kind in ("retryable", "non_retryable"):
                raise BuildSageError("scripted failure", retryable=plan.kind == "retryable")
            if plan.kind in ("retry_ok", "retry_fail"):
                for _ in range(plan.retries):  # failed attempts inside the node
                    self.attempts[name] += 1
                if plan.kind == "retry_fail":
                    raise BuildSageError("retries exhausted", retryable=True)
            result = dict(behave(state))
            if plan.kind == "degraded" and name in ("analyze_logs",):
                result["log_analysis"] = {
                    JOB_ID: make_agent_output(
                        "log", make_log_analysis_output(), status=AgentStatus.DEGRADED
                    )
                }
            return result

        return fn


def _scenario_kwargs(path: str) -> dict[str, Any]:
    if path == "unsupported":
        return {
            "classification": make_failure_classification(
                outcome=ClassificationOutcome.UNSUPPORTED, category=None, candidates=()
            )
        }
    if path == "no_logs":
        return {"processed": {JOB_ID: make_processed_log(status="no_segments", segments=())}}
    if path == "early_failure":
        return {"run": make_workflow_run(conclusion="success")}
    return {}


@given(scenarios)
def test_execution_terminates_within_budget_with_one_record_per_executed_node(
    scenario: dict[str, Any],
) -> None:
    max_steps: int = scenario["max_steps"]
    fakes = ScriptedFakes(scenario["plan"], **_scenario_kwargs(scenario["path"]))
    graph = build_graph(fakes.nodes(), load_settings(env_file=None, max_steps=max_steps))
    request = InvestigationRequest(repository=REPOSITORY, run_id=RUN_ID)

    final = run_investigation(graph, initial_state(INVESTIGATION_ID, request))  # must not raise

    records = final.get("step_records", ())
    executed = Counter(fakes.calls)
    assert final.get("step_count", 0) <= max_steps
    assert len(records) == final.get("step_count", 0)
    assert Counter(rec.name for rec in records) == executed
    assert all(count == 1 for count in executed.values())  # acyclic: once per node
    if max_steps >= CLOSING_STEP_RESERVE:
        assert r.PERSIST_INVESTIGATION in executed  # the reserve lets the closing path finish
