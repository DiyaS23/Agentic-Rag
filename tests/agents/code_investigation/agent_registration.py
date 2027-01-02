"""Developer A registers the Code Investigation Agent with the shared agent suites (task 18.1).

Owner: Developer A. TEST-ONLY. Nothing in ``tests/contracts`` needs to change.
See ``tests/contracts/agent_registry.py`` for the protocol.

The agent runs against ``StubCodeRetriever`` over a generated corpus (or a fault fake). The upstream
log output is the factory's default log output, or empty when the scenario has no facts. The
allowed evidence IDs are the upstream citation IDs plus the code evidence the run retrieved.
"""

from __future__ import annotations

from typing import Any

from buildsage.agents.code_investigation.agent import AGENT_NAME, CodeInvestigationAgent
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import AgentInput, CodeInvestigationInput, LogAnalysisOutput
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import LLMClient
from buildsage.contracts.testing.factories import (
    COMMIT_SHA,
    JOB_ID,
    REPOSITORY,
    make_code_corpus_entry,
    make_code_investigation_input,
    make_log_analysis_output,
    make_log_evidence_view,
)
from tests.contracts.agent_registry import (
    AgentCase,
    AgentRun,
    Scenario,
    make_retriever_fault,
    make_scenario_classification,
    register_agent_factory,
)

CONTEXT = 8000


class _Snapshot:
    """A minimal ``SourceProvider``: the stubs only read the repository and commit."""

    def __init__(self, repository: RepositoryRef, commit_sha: str) -> None:
        self.repository = repository
        self.commit_sha = commit_sha

    def list_files(self) -> tuple[Any, ...]:
        raise AssertionError("the agent must not read files")

    def read_file(self, path: str) -> bytes:
        raise AssertionError("the agent must not read files")


def _source_for(repository: RepositoryRef, commit_sha: str) -> _Snapshot:
    return _Snapshot(repository, commit_sha)


def factory(*, llm: LLMClient, scenario: Scenario) -> AgentCase:
    """The real agent, a scripted LLM and a stub code retriever over the scenario's chunks."""
    corpus = [
        make_code_corpus_entry(
            f"chunk-{i}",
            text or "x",
            path=f"src/main/java/com/acme/order/{'OrderService' if i == 0 else f'Class{i}'}.java",
            start_line=10 * i + 1,
            end_line=10 * i + 9,
        )
        for i, text in enumerate(scenario.code_chunks)
    ]
    retriever, lookup, indexer = make_retriever_fault(scenario.retrieval, corpus)
    log_output = make_log_analysis_output() if scenario.with_facts else LogAnalysisOutput()
    payload: CodeInvestigationInput = make_code_investigation_input(
        log_output=log_output,
        classification=make_scenario_classification(scenario.classification, job_id=JOB_ID),
        repository=REPOSITORY,
        commit_sha=COMMIT_SHA,
        evidence_view=make_log_evidence_view() if scenario.with_facts else (),
    )
    agent_input = AgentInput[CodeInvestigationInput](
        investigation_id="inv-totality",
        job_id=JOB_ID,
        payload=payload,
        context_budget=CONTEXT,
    )
    agent = CodeInvestigationAgent(
        llm,
        PromptFramer(max_prompt_tokens=CONTEXT),
        retriever,
        lookup,
        indexer,
        _source_for,
        clock=lambda: 1.0,
    )
    upstream = frozenset(e.evidence_id for e in payload.evidence_view)

    def execute() -> AgentRun:
        result = agent.run_with_evidence(agent_input)
        return AgentRun(result.output, upstream | {e.evidence_id for e in result.evidence})

    return AgentCase(execute)


register_agent_factory(AGENT_NAME, factory)
