"""Registers the Knowledge Retrieval Agent with the shared agent suites (task 18.1).

Test-only. Added by Developer A at the user's request, for Developer B's agent. Nothing in
``tests/contracts`` needs to change. See ``tests/contracts/agent_registry.py`` for the protocol.

The agent runs against ``StubKnowledgeRetriever`` over a corpus built from the scenario's
``code_chunks`` (used as knowledge document texts). ``raises`` and ``error_response`` use
``make_retriever_fault``, which serves any retriever shape. ``index_fails`` has no meaning for a
knowledge retriever (there is no index build), so it behaves like ``ok``. The log facts are the
factory defaults when the scenario has facts, otherwise empty. The scenario's segment texts become
the log findings summary. The agent has no evidence in its input, so the allowed IDs are those of
the knowledge items it retrieved.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from buildsage.agents.knowledge_retrieval.agent import AGENT_NAME, KnowledgeRetrievalAgent
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import AgentInput, KnowledgeRetrievalInput
from buildsage.contracts.pipeline import LogFacts
from buildsage.contracts.protocols import LLMClient
from buildsage.contracts.retrieval import Retriever
from buildsage.contracts.testing.factories import (
    JOB_ID,
    make_failed_job,
    make_knowledge_corpus_entry,
    make_knowledge_retrieval_input,
    make_log_facts,
    wrap_agent_input,
)
from buildsage.contracts.testing.stub_retrievers import StubKnowledgeRetriever
from tests.contracts.agent_behaviours import CitationSpec, Pool, Step, StepKind
from tests.contracts.agent_registry import (
    AgentCase,
    AgentRun,
    Scenario,
    make_retriever_fault,
    make_scenario_classification,
    register_agent_factory,
)

CONTEXT = 8000
MAX_SUMMARY_CHARS = 500


def _cited_id(spec: CitationSpec, pool: Pool, *, force_unknown: bool) -> str:
    if force_unknown or spec.fabricate or not pool:
        return spec.fake_id
    return pool[spec.pool_index % len(pool)][0]


def _excerpt_line(pool: Pool, evidence_id: str) -> str:
    """A line of the excerpt: the block text is a header line followed by the excerpt."""
    for known, text in pool:
        if known == evidence_id:
            lines = [ln.strip() for ln in text.split("\n")[1:] if ln.strip()]
            return lines[0][:80] if lines else ""
    return ""


def build_knowledge_draft(schema: type[BaseModel], step: Step, pool: Pool) -> dict[str, Any]:
    """Map the scripted findings onto ``KnowledgeDraft``: one group and item per finding."""
    unknown = step.kind is StepKind.UNKNOWN_IDS
    items: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for finding in step.findings:
        ids = [_cited_id(c, pool, force_unknown=unknown) for c in finding.citations]
        grounded = [_excerpt_line(pool, i) for i in ids]
        for evidence_id, line in zip(ids, grounded, strict=True):
            items.append(
                {
                    "evidence_id": evidence_id,
                    "stated_cause": line or finding.statement,
                    "stated_fix": finding.limitations[0] if finding.limitations else None,
                    "stated_verification": line or None,
                }
            )
        cause = next((ln for ln in grounded if ln), finding.statement)
        groups.append({"cause": cause, "evidence_ids": ids})
    conflicts = [
        {"group_a": n, "group_b": n + 1, "reason": step.missing_information[0]}
        if step.missing_information
        else {"group_a": n, "group_b": n + 1}
        for n in range(1, len(groups))
    ]
    data: dict[str, Any] = {"items": items, "cause_groups": groups, "conflicts": conflicts}
    return {k: v for k, v in data.items() if k in schema.model_fields}


def _retriever(scenario: Scenario) -> Retriever:
    corpus = [
        make_knowledge_corpus_entry(
            f"KB-{i}",
            text if text.strip() else "x",
            doc_type="incident" if i % 2 else "doc",
        )
        for i, text in enumerate(scenario.code_chunks)
    ]
    if scenario.retrieval in ("raises", "error_response"):
        return make_retriever_fault(scenario.retrieval, [])[0]
    return StubKnowledgeRetriever(corpus if scenario.retrieval != "no_results" else ())


def factory(*, llm: LLMClient, scenario: Scenario) -> AgentCase:
    """The real agent, a scripted LLM and a stub knowledge retriever."""
    llm.draft_builder = build_knowledge_draft  # type: ignore[attr-defined]
    summary = tuple(
        text.strip()[:MAX_SUMMARY_CHARS] for text in scenario.segment_texts if text.strip()
    )
    payload: KnowledgeRetrievalInput = make_knowledge_retrieval_input(
        job=make_failed_job(),
        classification=make_scenario_classification(scenario.classification, job_id=JOB_ID),
        log_facts=make_log_facts() if scenario.with_facts else LogFacts(),
        log_findings_summary=summary if scenario.with_facts else (),
    )
    agent_input: AgentInput[KnowledgeRetrievalInput] = wrap_agent_input(
        payload, job_id=JOB_ID, investigation_id="inv-totality", context_budget=CONTEXT
    )
    agent = KnowledgeRetrievalAgent(
        _retriever(scenario),
        llm,
        PromptFramer(max_prompt_tokens=CONTEXT),
        clock=lambda: 1.0,
    )

    def execute() -> AgentRun:
        output, evidence = agent.run_with_evidence(agent_input)
        return AgentRun(output, frozenset(e.evidence_id for e in evidence))

    return AgentCase(execute)


register_agent_factory(AGENT_NAME, factory)
