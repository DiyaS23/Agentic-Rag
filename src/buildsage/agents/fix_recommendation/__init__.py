"""BuildSage fix_recommendation package (Developer B, tasks 17.1 and 17.2)."""

from buildsage.agents.fix_recommendation.agent import (
    AGENT_NAME,
    PROMPT_VERSION,
    FixRecommendationAgent,
    load_prompt,
    summarize_inputs,
)
from buildsage.agents.fix_recommendation.guard import (
    NO_DIRECT_EVIDENCE_NOTE,
    DraftAlternative,
    DraftFixCitation,
    DraftRecommendation,
    FixDraft,
    GuardOutcome,
    guard_recommendations,
)

__all__ = [
    "AGENT_NAME",
    "NO_DIRECT_EVIDENCE_NOTE",
    "PROMPT_VERSION",
    "DraftAlternative",
    "DraftFixCitation",
    "DraftRecommendation",
    "FixDraft",
    "FixRecommendationAgent",
    "GuardOutcome",
    "guard_recommendations",
    "load_prompt",
    "summarize_inputs",
]
