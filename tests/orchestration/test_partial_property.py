"""Property 25: partial-result propagation (task 23.4).

**Validates: Requirements 15.7, 17.10, 25.6**

For any set of failing or degraded steps injected into the workflow, the investigation completes
with ``partial = true`` exactly when that set is non-empty, and ``failed_components`` equals that
set. The fake ``generate_report`` node calls :func:`partial_status`, as the report builder must.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from buildsage.common.errors import NotFoundError
from buildsage.common.settings import load_settings
from buildsage.contracts.enums import (
    AgentStatus,
    ClassificationOutcome,
    InvestigationStatus,
    SupportLevel,
)
from buildsage.contracts.report import InvestigationRequest
from buildsage.contracts.testing.factories import (
    INVESTIGATION_ID,
    REPOSITORY,
    RUN_ID,
    make_agent_output,
    make_failure_classification,
    make_log_analysis_output,
)
from buildsage.orchestration.graph import build_graph, run_investigation
from buildsage.orchestration.partial import partial_status
from buildsage.orchestration.state import InvestigationState, initial_state
from buildsage.orchestration.wrapper import NodeFn
from tests.orchestration.test_graph import Fakes

# Steps that always run when the run has failed (the two earlier nodes route to finalize_error
# instead of a report, and the last two run after the report is built).
INJECTABLE = (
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
)
AGENT_NODES = frozenset(
    {"analyze_logs", "investigate_code", "retrieve_knowledge", "recommend_fixes"}
)
AGENT_KEYS = {
    "analyze_logs": "log_analysis",
    "investigate_code": "code_investigation",
    "retrieve_knowledge": "knowledge",
    "recommend_fixes": "fixes",
}


class InjectingFakes(Fakes):
    """Fakes whose chosen nodes raise (``failing``) or return degraded output (``degraded``)."""

    def __init__(self, failing: frozenset[str], degraded: frozenset[str], **scenario: Any) -> None:
        super().__init__(**scenario)
        self.failing = failing
        self.degraded = degraded
        self.report_view: tuple[bool, frozenset[str]] | None = None

    def _make(self, name: str) -> NodeFn:
        base = super()._make(name)

        def fn(state: InvestigationState) -> Mapping[str, Any]:
            if name in self.failing:
                self._record(name, state)
                raise NotFoundError("injected failure")
            result = dict(base(state))
            if name in self.degraded:
                # Agents return {job_id: AgentOutput}; the wrapper only reads the status.
                job_ids = state.get("jobs", {}) or {0: None}
                result[AGENT_KEYS[name]] = {
                    job_id: make_agent_output(
                        name, make_log_analysis_output(), status=AgentStatus.DEGRADED
                    )
                    for job_id in job_ids
                }
            if name == "generate_report":
                self.report_view = partial_status(state)  # type: ignore[arg-type]
            return result

        return fn


@st.composite
def injections(draw: st.DrawFn) -> tuple[frozenset[str], frozenset[str], bool]:
    failing = draw(st.frozensets(st.sampled_from(INJECTABLE)))
    degradable = sorted(AGENT_NODES - failing)
    degraded = draw(st.frozensets(st.sampled_from(degradable))) if degradable else frozenset()
    supported = draw(st.booleans())
    return failing, degraded, supported


def _run(fakes: InjectingFakes) -> InvestigationState:
    graph = build_graph(fakes.nodes(), load_settings(env_file=None))
    request = InvestigationRequest(repository=REPOSITORY, run_id=RUN_ID)
    return run_investigation(graph, initial_state(INVESTIGATION_ID, request))


@given(injections())
def test_partial_is_true_exactly_when_failed_set_is_non_empty(
    injected: tuple[frozenset[str], frozenset[str], bool],
) -> None:
    failing, degraded, supported = injected
    scenario: dict[str, Any] = {}
    if not supported:  # unsupported path: the knowledge and fix branches never run
        scenario["classification"] = make_failure_classification(
            outcome=ClassificationOutcome.UNSUPPORTED,
            category=None,
            support_level=SupportLevel.WEAK,
        )
    fakes = InjectingFakes(failing, degraded, **scenario)
    final = _run(fakes)

    # Injected steps that the route actually executes (a failed early step can skip later ones).
    expected = frozenset((failing | degraded) & set(fakes.calls))
    assert final["status"] is InvestigationStatus.COMPLETED
    assert fakes.report_view is not None
    partial, components = fakes.report_view
    assert partial is bool(expected)
    assert components == expected
    assert partial_status(final)[0] is bool(expected)


def test_clean_run_is_not_partial() -> None:
    fakes = InjectingFakes(frozenset(), frozenset())
    _run(fakes)
    assert fakes.report_view == (False, frozenset())


def test_failed_and_degraded_branches_are_both_named() -> None:
    fakes = InjectingFakes(frozenset({"retrieve_knowledge"}), frozenset({"investigate_code"}))
    _run(fakes)
    assert fakes.report_view == (True, frozenset({"retrieve_knowledge", "investigate_code"}))
