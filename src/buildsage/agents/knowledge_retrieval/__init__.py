"""BuildSage knowledge_retrieval package (Developer B, tasks 16.1 and 16.2)."""

from buildsage.agents.knowledge_retrieval.agent import (
    AGENT_NAME,
    PROMPT_VERSION,
    KnowledgeDraft,
    KnowledgeRetrievalAgent,
    guard_draft,
    load_prompt,
)
from buildsage.agents.knowledge_retrieval.queries import (
    KnowledgeQueryConfig,
    PlannedKnowledgeQuery,
    build_query_text,
    collect_results,
    error_signature,
    plan_queries,
    run_queries,
)

__all__ = [
    "AGENT_NAME",
    "PROMPT_VERSION",
    "KnowledgeDraft",
    "KnowledgeQueryConfig",
    "KnowledgeRetrievalAgent",
    "PlannedKnowledgeQuery",
    "build_query_text",
    "collect_results",
    "error_signature",
    "guard_draft",
    "load_prompt",
    "plan_queries",
    "run_queries",
]
