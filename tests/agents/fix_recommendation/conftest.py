"""Fixtures of the Fix Recommendation Agent tests (Developer B). Built from the shared contracts and
the 11.6 scenarios only: no Developer A code, no orchestrator, no synthesizer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from buildsage.agents.fix_recommendation.agent import FixRecommendationAgent
from buildsage.agents.fix_recommendation.guard import (
    DraftFixCitation,
    DraftRecommendation,
    FixDraft,
)
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import AgentInput, FixRecommendationInput
from buildsage.contracts.enums import CitationRole, EpistemicStatus
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_llm import FakeLLMClient

ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = ROOT / "datasets" / "dev_b" / "recommendations"


def scenario(scenario_id: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((SCENARIOS / f"{scenario_id}.json").read_text("utf-8"))
    return data


def scenario_input(scenario_id: str) -> FixRecommendationInput:
    return FixRecommendationInput.model_validate(scenario(scenario_id)["input"])


def wrap(payload: FixRecommendationInput) -> AgentInput[FixRecommendationInput]:
    return f.wrap_agent_input(payload, context_budget=4000)


def rec(
    title: str = "Initialize the customer in the test setup",
    *,
    cites: tuple[tuple[str, CitationRole], ...] = (),
    status: EpistemicStatus = EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
    steps: tuple[str, ...] = ("Re-run createOrder_ShouldReturnOrder and check that it passes.",),
    **extra: Any,
) -> DraftRecommendation:
    return DraftRecommendation(
        title=title,
        description=extra.pop("description", "Create the Customer in @BeforeEach before the call."),
        rationale=extra.pop("rationale", "The log shows the customer is null at the call."),
        status=status,
        citations=[DraftFixCitation(evidence_id=e, role=r) for e, r in cites],
        verification_steps=list(steps),
        **extra,
    )


def make_agent(llm: FakeLLMClient, *, budget: int = 6000) -> FixRecommendationAgent:
    return FixRecommendationAgent(llm, PromptFramer(max_prompt_tokens=budget), clock=lambda: 0.0)


def draft_with(*recs: DraftRecommendation, **extra: Any) -> FixDraft:
    return FixDraft(recommendations=list(recs), **extra)
