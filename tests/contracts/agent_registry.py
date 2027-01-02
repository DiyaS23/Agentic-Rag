"""Registry of agent factories for the shared agent contract suites (task 18.1, Property 17).

TEST-ONLY. The running application never imports this module. It feeds
``tests/contracts/test_agent_totality_property.py`` and any later cross-agent suite (task 18.2).

Each developer registers **their own agents from their own test folder**, so nobody edits a shared
file. This module finds registration modules on its own: it imports every
``tests/**/agent_registration.py`` (any depth). Today:

* Developer A: ``tests/agents/log_analysis/agent_registration.py`` and
  ``tests/agents/code_investigation/agent_registration.py``
* Developer B (to add with tasks 16.2 and 17.2):
  ``tests/agents/knowledge_retrieval/agent_registration.py`` and
  ``tests/agents/fix_recommendation/agent_registration.py``

How to register an agent
------------------------
Create the module and call :func:`register_agent_factory` at import time::

    from tests.contracts.agent_registry import AgentCase, AgentRun, Scenario, register_agent_factory

    def factory(*, llm: LLMClient, scenario: Scenario) -> AgentCase:
        agent = MyAgent(llm, PromptFramer(max_prompt_tokens=8000), ...)   # build with the fakes
        agent_input = ...                                                  # a valid AgentInput[...]
        def execute() -> AgentRun:
            return AgentRun(agent.run(agent_input), allowed_evidence_ids=frozenset(...))
        return AgentCase(execute)

    register_agent_factory("knowledge_retrieval", factory)

The contract:

* ``name`` is one of :data:`AGENT_NAMES` (the contract has no enum for agent names, so this tuple
  is the single list used by the completeness guard). ``AgentOutput.agent`` must equal it.
* ``llm`` is a ``BehaviourLLM`` (``tests/contracts/agent_behaviours.py``). It is scripted per
  example and can raise the typed LLM errors, a prompt-budget error and arbitrary exceptions. It
  answers a *valid* step by building a dict for the schema the agent asks for. The default builder
  fills the fields ``findings`` (statement, status, kind, citations, limitations),
  ``relationships`` and ``missing_information``, and cites evidence IDs it finds in the prompt's
  data blocks. If your draft schema has other fields, set ``llm.draft_builder = my_builder``
  (signature ``(schema, step, pool) -> dict``, see ``DraftBuilder``) inside your factory. A builder
  that produces something the schema rejects is treated as invalid LLM output, like the real client.
* ``scenario`` carries the input-side variation: an empty or populated evidence view
  (``segment_texts``, ``code_chunks``, ``with_facts``), the classification outcome and the
  retrieval mode (``ok``, ``no_results``, ``error_response``, ``raises``, ``index_fails``).
  Use what applies to your agent and ignore the rest. Retrieval fakes are the stubs from
  ``buildsage.contracts.testing.stub_retrievers`` and ``FakeEmbedder``. Use
  ``make_retriever_fault`` for the failure modes.
* ``AgentCase.execute()`` runs the agent once and returns
  ``AgentRun(output, allowed_evidence_ids)``.
  ``allowed_evidence_ids`` is the input view: every ID the agent may cite or point at (IDs in its
  input plus IDs of evidence it retrieved). The suite asserts that every ``evidence_id`` in the
  output payload is in that set.
* Use a fixed clock (``clock=lambda: 1.0``). The factory must not read files or the network.

The suite asserts, for at least 100 generated examples per registered agent: ``execute`` never
raises, the output is a schema-valid ``AgentOutput`` that survives a JSON round trip, ``status`` is
in the enum, ``failed`` carries an ``ErrorInfo`` and no payload, ``ok`` and ``degraded`` carry a
payload, and every cited evidence ID is in the input view.

The completeness test ``test_all_four_agents_are_registered`` is ``xfail(strict=True)`` until
Developer B registers both agents. When it starts passing, pytest reports XPASS(strict) as a
failure. Remove the marker in the same change.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from buildsage.contracts.agents import AgentOutput
from buildsage.contracts.enums import ClassificationOutcome, FailureCategory, SupportLevel
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import CategoryCandidate, FailureClassification
from buildsage.contracts.protocols import CodeIndexer, CodeLookup, LLMClient
from buildsage.contracts.retrieval import Retriever
from buildsage.contracts.testing.stub_retrievers import CorpusEntry, StubCodeRetriever

REGISTRATION_MODULE: Final = "agent_registration"

AGENT_NAMES: Final = (
    "log_analysis",
    "code_investigation",
    "knowledge_retrieval",
    "fix_recommendation",
)
"""The four agents of the contract. There is no ``AgentName`` enum in ``buildsage.contracts``."""

ClassificationKind = Literal["classified", "ambiguous", "unsupported", "unclassified"]
RetrievalMode = Literal["ok", "no_results", "error_response", "raises", "index_fails"]


@dataclass(frozen=True, slots=True)
class Scenario:
    """Input-side variation of one example. Defaults describe the normal case.

    Attributes:
        segment_texts: Texts of the log segments of the job. Empty means an empty log view.
        classification: Outcome of the failure classification.
        with_facts: Whether the extracted log facts (and, for downstream agents, the upstream log
            findings) are present.
        code_chunks: Contents of the code chunks of the stub corpus. Empty means an empty corpus.
        retrieval: How the retrieval fakes behave.
    """

    segment_texts: tuple[str, ...] = (
        'java.lang.NullPointerException: Cannot invoke "Customer.getId()" because "customer" is '
        "null\n\tat com.acme.order.OrderService.createOrder(OrderService.java:42)",
    )
    classification: ClassificationKind = "classified"
    with_facts: bool = True
    code_chunks: tuple[str, ...] = (
        "public Order createOrder(Customer customer) {\n    return repo.save(customer);\n}",
    )
    retrieval: RetrievalMode = "ok"


@dataclass(frozen=True, slots=True)
class AgentRun:
    """Result of one execution: the output and the evidence IDs of the input view."""

    output: AgentOutput[Any]
    allowed_evidence_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class AgentCase:
    """One agent wired to its fakes, with a valid input. ``execute`` runs it once."""

    execute: Callable[[], AgentRun]


class AgentFactory(Protocol):
    """Builds an agent and a valid input for one example. See the module docstring."""

    def __call__(self, *, llm: LLMClient, scenario: Scenario) -> AgentCase: ...


_REGISTRY: dict[str, AgentFactory] = {}


def register_agent_factory(name: str, factory: AgentFactory) -> None:
    """Register the factory of one agent.

    Raises:
        ValueError: ``name`` is not one of :data:`AGENT_NAMES`, or is already registered.
    """
    if name not in AGENT_NAMES:
        msg = f"unknown agent {name!r}, expected one of {AGENT_NAMES}"
        raise ValueError(msg)
    if name in _REGISTRY:
        msg = f"agent {name!r} is already registered"
        raise ValueError(msg)
    _REGISTRY[name] = factory


def unregister_agent_factory(name: str) -> None:
    """Remove a factory. Only tests of the registry itself need this."""
    _REGISTRY.pop(name, None)


def discover_registration_modules() -> list[str]:
    """Module names of every ``tests/**/agent_registration.py``, sorted."""
    root = Path(__file__).resolve().parents[1]
    found = [
        ".".join(("tests", *path.relative_to(root).with_suffix("").parts))
        for path in root.rglob(f"{REGISTRATION_MODULE}.py")
    ]
    return sorted(found)


def _load_registrations() -> None:
    for module in discover_registration_modules():
        importlib.import_module(module)


def registered() -> dict[str, AgentFactory]:
    """A copy of the registry: agent name to factory, sorted by name."""
    return dict(sorted(_REGISTRY.items()))


# ------------------------------------------------------------------------ retrieval fault fakes
class _RaisingRetriever:
    """Retriever, lookup and indexer that raise an unexpected exception."""

    def retrieve(self, query: object) -> Any:
        raise RuntimeError("boom")

    def lookup(self, query: object) -> Any:
        raise RuntimeError("boom")

    def ensure_index(self, source: object) -> Any:
        raise RuntimeError("boom")


class _IndexFailing(StubCodeRetriever):
    def ensure_index(self, source: Any) -> Any:
        from buildsage.common.errors import IndexBuildError

        msg = "index build failed"
        raise IndexBuildError(msg)


def make_retriever_fault(
    mode: RetrievalMode, corpus: list[CorpusEntry]
) -> tuple[Retriever, CodeLookup, CodeIndexer]:
    """Build the code retrieval fakes for ``mode``: retriever, lookup and indexer.

    ``ok`` serves ``corpus``. ``no_results`` serves an empty corpus. ``error_response`` answers
    every call with ``status=error``. ``raises`` raises ``RuntimeError`` from every call.
    ``index_fails`` raises ``IndexBuildError`` from ``ensure_index``.
    """
    if mode == "raises":
        raising = _RaisingRetriever()
        return raising, raising, raising
    if mode == "error_response":
        erring = StubCodeRetriever(
            corpus,
            error=ErrorInfo(
                code="retrieval.unavailable",
                message="the index is unavailable",
                component="retrieval",
                retryable=True,
            ),
        )
        return erring, erring, erring
    if mode == "index_fails":
        failing = _IndexFailing(corpus)
        return failing, failing, failing
    stub = StubCodeRetriever(corpus if mode == "ok" else ())
    return stub, stub, stub


def make_scenario_classification(
    kind: ClassificationKind, *, job_id: int, evidence_ids: tuple[str, ...] = ()
) -> FailureClassification:
    """A valid ``FailureClassification`` of the given outcome kind for ``job_id``."""
    if kind == "classified":
        return FailureClassification(
            job_id=job_id,
            outcome=ClassificationOutcome.CLASSIFIED,
            category=FailureCategory.UNIT_TEST,
            support_level=SupportLevel.STRONG,
            rationale="A test failed.",
            evidence_ids=evidence_ids,
        )
    if kind == "ambiguous":
        return FailureClassification(
            job_id=job_id,
            outcome=ClassificationOutcome.AMBIGUOUS,
            candidates=(
                CategoryCandidate(category=FailureCategory.UNIT_TEST),
                CategoryCandidate(category=FailureCategory.COMPILATION_BUILD),
            ),
            support_level=SupportLevel.WEAK,
            rationale="Two categories fit.",
            evidence_ids=evidence_ids,
        )
    outcome = (
        ClassificationOutcome.UNSUPPORTED
        if kind == "unsupported"
        else ClassificationOutcome.UNCLASSIFIED
    )
    return FailureClassification(
        job_id=job_id,
        outcome=outcome,
        support_level=SupportLevel.NONE,
        rationale="No supported category.",
    )


_load_registrations()  # last, so registration modules can import everything above
