"""Registers the Fix Recommendation Agent with the shared agent suites (task 18.1).

Test-only. Added by Developer A at the user's request, for Developer B's agent. Nothing in
``tests/contracts`` needs to change. See ``tests/contracts/agent_registry.py`` for the protocol.

The agent has no retriever, so the scenario's retrieval mode does not apply. The evidence view holds
one log segment per ``segment_texts`` entry and one code excerpt per ``code_chunks`` entry, so an
empty scenario gives the empty view. With facts the log analysis output is present. The code,
knowledge and synthesis inputs are always absent (Q-3). The allowed evidence IDs are the IDs of the
evidence view: the guard must drop every other citation.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from buildsage.agents.fix_recommendation.agent import AGENT_NAME, FixRecommendationAgent
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import AgentInput, FixRecommendationInput
from buildsage.contracts.evidence import CodeRef, EvidenceItem
from buildsage.contracts.protocols import LLMClient
from buildsage.contracts.testing.factories import (
    COMMIT_SHA,
    JOB_ID,
    REPOSITORY,
    make_fix_recommendation_input,
    make_log_analysis_output,
    make_log_segment,
    wrap_agent_input,
)
from tests.contracts.agent_behaviours import CitationSpec, Pool, Step, StepKind
from tests.contracts.agent_registry import (
    AgentCase,
    AgentRun,
    Scenario,
    make_scenario_classification,
    register_agent_factory,
)

CONTEXT = 8000
ABSENT = ("code_output", "knowledge_output", "root_causes")


def _citation(spec: CitationSpec, pool: Pool, *, force_unknown: bool) -> dict[str, Any]:
    if force_unknown or spec.fabricate or not pool:
        return {"evidence_id": spec.fake_id, "role": spec.role.value}
    return {"evidence_id": pool[spec.pool_index % len(pool)][0], "role": spec.role.value}


def build_fix_draft(schema: type[BaseModel], step: Step, pool: Pool) -> dict[str, Any]:
    """Map the scripted findings onto ``FixDraft``: one recommendation per finding.

    Two or more recommendations are offered as alternatives. ``missing_information`` becomes
    ``evidence_needed`` and marks the draft insufficient when present.
    """
    unknown = step.kind is StepKind.UNKNOWN_IDS
    recommendations = [
        {
            "title": f.statement,
            "description": f.statement,
            "rationale": f.kind,
            "status": f.status.value,
            "citations": [_citation(c, pool, force_unknown=unknown) for c in f.citations],
            "verification_steps": list(f.limitations),
            "caveats": list(f.limitations[1:]),
            "risk_notes": list(f.limitations[:1]),
        }
        for f in step.findings
    ]
    alternatives = (
        [{"recommendation_numbers": list(range(1, len(recommendations) + 1)), "reason": "either"}]
        if len(recommendations) >= 2
        else []
    )
    data: dict[str, Any] = {
        "recommendations": recommendations,
        "alternatives": alternatives,
        "insufficient_evidence": bool(step.missing_information),
        "evidence_needed": list(step.missing_information),
    }
    return {k: v for k, v in data.items() if k in schema.model_fields}


def _evidence_view(scenario: Scenario) -> tuple[EvidenceItem, ...]:
    view: dict[str, EvidenceItem] = {}
    if scenario.with_facts:
        default = make_log_segment().to_evidence_item()
        view[default.evidence_id] = default
    for i, text in enumerate(scenario.segment_texts):
        segment = make_log_segment(
            start_line=200 + 10 * i, end_line=205 + 10 * i, text=text if text.strip() else "x"
        ).to_evidence_item()
        view[segment.evidence_id] = segment
    for i, text in enumerate(scenario.code_chunks):
        ref = CodeRef(
            repository=REPOSITORY.full_name,
            commit_sha=COMMIT_SHA,
            path=f"src/main/java/com/acme/order/Class{i}.java",
            start_line=10 * i + 1,
            end_line=10 * i + 9,
        )
        code = EvidenceItem.create(
            reference=ref,
            content=text if text.strip() else "x",
            registered_by="code_retrieval",
            relevance=0.5,
        )
        view[code.evidence_id] = code
    return tuple(view.values())


def factory(*, llm: LLMClient, scenario: Scenario) -> AgentCase:
    """The real agent, a scripted LLM and an input with only the log output present."""
    llm.draft_builder = build_fix_draft  # type: ignore[attr-defined]
    view = _evidence_view(scenario)
    payload: FixRecommendationInput = make_fix_recommendation_input(
        absent=ABSENT,
        classification=make_scenario_classification(scenario.classification, job_id=JOB_ID),
        log_output=make_log_analysis_output() if scenario.with_facts else None,
        evidence_view=view,
    )
    agent_input: AgentInput[FixRecommendationInput] = wrap_agent_input(
        payload, job_id=JOB_ID, investigation_id="inv-totality", context_budget=CONTEXT
    )
    agent = FixRecommendationAgent(llm, PromptFramer(max_prompt_tokens=CONTEXT), clock=lambda: 1.0)
    allowed = frozenset(e.evidence_id for e in view)

    def execute() -> AgentRun:
        return AgentRun(agent.run(agent_input), allowed)

    return AgentCase(execute)


register_agent_factory(AGENT_NAME, factory)
