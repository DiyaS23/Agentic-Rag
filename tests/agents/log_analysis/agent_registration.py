"""Developer A registers the Log Analysis Agent with the shared agent suites (task 18.1).

Owner: Developer A. TEST-ONLY. Nothing in ``tests/contracts`` needs to change.
See ``tests/contracts/agent_registry.py`` for the protocol.
"""

from __future__ import annotations

from buildsage.agents.log_analysis.agent import AGENT_NAME, LogAnalysisAgent
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import AgentInput, LogAnalysisInput
from buildsage.contracts.protocols import LLMClient
from buildsage.contracts.testing.factories import (
    JOB_ID,
    make_log_analysis_input,
    make_log_segment,
)
from tests.contracts.agent_registry import (
    AgentCase,
    AgentRun,
    Scenario,
    make_scenario_classification,
    register_agent_factory,
)

CONTEXT = 8000


def factory(*, llm: LLMClient, scenario: Scenario) -> AgentCase:
    """The real agent, a scripted LLM, and a job whose log has the scenario's segments."""
    segments = tuple(
        make_log_segment(start_line=10 * i + 1, end_line=10 * i + 2, text=text or "x")
        for i, text in enumerate(scenario.segment_texts)
    )
    payload = make_log_analysis_input(
        segments=segments,
        classification=make_scenario_classification(
            scenario.classification,
            job_id=JOB_ID,
            evidence_ids=tuple(s.segment_id for s in segments[:1]),
        ),
    )
    agent_input = AgentInput[LogAnalysisInput](
        investigation_id="inv-totality",
        job_id=JOB_ID,
        payload=payload,
        context_budget=CONTEXT,
    )
    agent = LogAnalysisAgent(llm, PromptFramer(max_prompt_tokens=CONTEXT), clock=lambda: 1.0)

    def execute() -> AgentRun:
        return AgentRun(agent.run(agent_input), frozenset(s.segment_id for s in segments))

    return AgentCase(execute)


register_agent_factory(AGENT_NAME, factory)
